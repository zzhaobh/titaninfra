"""Exercise the DeepEP worker boundary on CPU with an explicitly simulated CUDA process group."""

import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.engine import _deepep as checks
from titaninfra.monitoring.ordinary import OrdinaryRunOutput


class _Buffer:
    dispatch = combine = get_buffer_size_hint = get_theoretical_num_sms = Mock()
    num_max_tokens_per_rank = 8
    num_bytes = 4096
    num_ranks = 2
    rank_idx = 1
    runtime = object()

    def get_comm_stream(self):
        return SimpleNamespace(device=torch.device("cuda", 0))

    def get_physical_domain_size(self):
        return 1, 2


class _Dispatcher:
    hidden_dim = 256
    num_max_tokens_per_rank = 8
    num_experts = 8
    top_k = 2

    def dispatch(self):
        pytest.fail("checking startup must never dispatch")

    def combine(self):
        pytest.fail("checking startup must never combine")


class _NCCL:
    pass


@pytest.fixture
def worker(monkeypatch):
    from torchtitan.models.common.moe import token_dispatcher
    from torchtitan.tools import utils

    from titaninfra.models import _deepep_group_uniform

    monkeypatch.setenv("LOCAL_RANK", "5")
    monkeypatch.delenv("EP_DISABLE_GIN", raising=False)
    monkeypatch.delenv("EP_SUPPRESS_NCCL_CHECK", raising=False)
    device = torch.device("cuda", 0)
    group = SimpleNamespace(size=lambda: 2, rank=lambda: 1, _get_backend=lambda d: _NCCL())
    mesh = SimpleNamespace(get_group=lambda axis: group if axis == "ep" else None)
    modules = [SimpleNamespace(token_dispatcher=_Dispatcher()) for _ in range(2)]
    engine = SimpleNamespace(
        device=device,
        model_parts=[SimpleNamespace(modules=lambda: modules)],
        parallelism_context=SimpleNamespace(spmd_sparse_mesh=lambda: mesh),
    )
    package = SimpleNamespace(ElasticBuffer=_Buffer, _C=SimpleNamespace(ElasticBuffer=_Buffer), __version__="2.1.0")
    buffer = _Buffer()
    buffer.group = group
    case = SimpleNamespace(
        engine=engine,
        group=group,
        modules=modules,
        buffer=buffer,
        package=package,
        current=0,
        capabilities=[(9, 0)],
        peer_invalid=False,
        votes=[],
    )

    @contextmanager
    def select(d):
        old, case.current = case.current, d.index
        try:
            yield
        finally:
            case.current = old

    def gather(out, local, *, group):
        assert group is case.group
        case.votes.append(local.tolist())
        out.copy_(local.repeat(2))
        if case.peer_invalid:
            out[0] += 1

    cuda = SimpleNamespace(
        device=select,
        current_device=lambda: case.current,
        device_count=lambda: len(case.capabilities),
        is_available=lambda: True,
        get_device_name=lambda d: "Mock CUDA device",
        get_device_capability=lambda d: case.capabilities[d.index],
        nccl=SimpleNamespace(version=lambda: (2, 29, 1)),
    )
    monkeypatch.setattr(utils, "device_module", cuda)
    monkeypatch.setattr(utils, "device_type", "cuda")
    monkeypatch.setattr(
        checks,
        "torch",
        SimpleNamespace(
            cuda=cuda,
            device=torch.device,
            version=SimpleNamespace(hip=None, cuda="13.2"),
            tensor=lambda data, *, dtype, device: torch.tensor(data, dtype=dtype),
            int64=torch.int64,
            empty=torch.empty,
            equal=torch.equal,
        ),
    )
    monkeypatch.setattr(
        checks,
        "dist",
        SimpleNamespace(
            is_nccl_available=lambda: True,
            is_initialized=lambda: True,
            ProcessGroupNCCL=_NCCL,
            get_rank=lambda: 5,
            get_process_group_ranks=lambda group: [4, 5],
            all_gather_into_tensor=gather,
        ),
    )
    monkeypatch.setattr(checks, "metadata", SimpleNamespace(version=lambda _: "2.1.0+local"))
    monkeypatch.setattr(checks, "_runtime", lambda: (package, SimpleNamespace(ElasticBuffer=_Buffer, _buffer=buffer)))
    monkeypatch.setattr(token_dispatcher, "_ep_process_group", lambda: group)
    monkeypatch.setattr(_deepep_group_uniform, "GroupUniformDeepEPTokenDispatcher", _Dispatcher)
    return case


def _verify(case):
    model = SimpleNamespace(cp=2, tp=2, ep=2)
    train = SimpleNamespace(local_batch_size=2, seq_len=16)
    return checks.verify_deepep_engine(model, train, case.engine, checks.check_deepep_worker())


def test_worker_checks_masked_device_and_actual_subgroup(worker):
    record = _verify(worker)
    assert json.loads(json.dumps(record)) == record
    assert record["execution_source"] == "bound_engine" and record["dispatcher_count"] == 2
    assert record["num_max_tokens_per_rank"] == 8 and record["buffer_bytes"] == 4096
    assert record["dispatcher_layouts"] == [{"hidden_dim": 256, "num_experts": 8, "top_k": 2, "count": 2}]
    assert record["ep_group_ranks"] == [4, 5] and record["global_rank"] == 5 and record["ep_rank"] == 1
    assert record["ep_backend"] == "deepep" and record["process_group_backend"] == "nccl"
    assert record["num_nvlink_ranks"] == 2 and record["visible_device_index"] == 0
    assert record["nccl_gin"] == "not_disabled_unverified"
    assert record["deep_ep_build"] == "2.1.0+local"
    assert len(worker.votes) == 1 and worker.votes[0][:2] == [8, 2]


def test_worker_uses_selected_gpu_and_restores_the_previous_device(worker, monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "1")
    worker.capabilities.append((8, 0))
    with pytest.raises(RuntimeError, match="SM90"):
        checks.check_deepep_worker()
    assert worker.current == 0
    worker.capabilities[1] = (9, 0)
    assert checks.check_deepep_worker()["visible_device_index"] == 1
    assert worker.current == 0


@pytest.mark.parametrize("problem", ["v2", "routing", "combine", "constructor", None])
def test_hybrid_requires_the_pinned_api_before_opening_output(worker, monkeypatch, problem):
    class Hybrid:
        def __init__(self, *, enable_custom_allgather):
            pytest.fail("preflight must not allocate a buffer")

        dispatch_with_permute = combine_with_unpermute = Mock()

    package = SimpleNamespace(ElasticBuffer=_Buffer)
    if problem != "v2":
        package.HybridEPBuffer = Hybrid
    if problem == "combine":
        del Hybrid.combine_with_unpermute
    if problem == "constructor":
        Hybrid.__init__ = lambda self: None
    module = SimpleNamespace(indices_to_map=None if problem == "routing" else Mock())
    monkeypatch.setitem(sys.modules, "deep_ep", package)
    monkeypatch.setitem(sys.modules, "deep_ep.hybrid_ep_buffer", module)
    if problem is None:
        assert checks.check_ep_worker("hybridep") is None
    else:
        with pytest.raises(RuntimeError, match="hybridep.*HybridEPBuffer.*indices_to_map"):
            OrdinaryRunOutput(
                SimpleNamespace(ep_backend="hybridep"), None, [], stage="sft", hf_ckpt_path=None, task_name=None
            )
    assert not worker.votes


@pytest.mark.parametrize("problem", ["cuda", "nccl", "gin", "build", "native"])
def test_unavailable_worker_stops_before_opening_output(worker, monkeypatch, problem):
    if problem == "cuda":
        checks.torch.cuda.is_available = lambda: False
    elif problem == "nccl":
        checks.dist.is_nccl_available = lambda: False
    elif problem == "gin":
        monkeypatch.setenv("EP_DISABLE_GIN", "1")
    elif problem == "build":
        monkeypatch.setattr(checks, "_runtime", Mock(side_effect=ImportError("missing extension")))
    else:
        worker.package._C = None
    with pytest.raises(RuntimeError, match="CUDA|NCCL|ElasticBuffer"):
        OrdinaryRunOutput(
            SimpleNamespace(ep_backend="deepep"), None, [], stage="sft", hf_ckpt_path=None, task_name=None
        )
    assert not worker.votes


@pytest.mark.parametrize(
    "problem,diagnostic",
    [
        ("absent", "no bound"),
        ("missing", "without its token dispatcher"),
        ("fallback", "GroupUniform"),
        ("method", "GroupUniform"),
        ("combine", "GroupUniform"),
        ("capacity", "dispatcher capacity"),
        ("buffer", "buffer capacity"),
        ("stale", "live ElasticBuffer"),
        ("membership", "membership"),
        ("backend", "actual CUDA EP group"),
        ("device", "active CUDA"),
        ("domain", "domain sizes"),
        ("peer", "workers disagree"),
    ],
)
def test_local_or_peer_failure_prevents_dispatch(worker, problem, diagnostic):
    if problem == "absent":
        worker.modules.clear()
    elif problem == "missing":
        worker.modules[0].routed_experts = object()
    elif problem == "fallback":
        worker.modules[1].token_dispatcher = object()
    elif problem == "method":
        worker.modules[1].token_dispatcher.dispatch = Mock()
    elif problem == "combine":
        worker.modules[1].token_dispatcher.combine = Mock()
    elif problem == "capacity":
        worker.modules[0].token_dispatcher.num_max_tokens_per_rank = 7
    elif problem == "buffer":
        worker.buffer.num_max_tokens_per_rank = 9
    elif problem == "stale":
        worker.buffer.group = object()
    elif problem == "membership":
        checks.dist.get_process_group_ranks = lambda g: [4, 6]
    elif problem == "backend":
        worker.group._get_backend = lambda d: object()
    elif problem == "device":
        worker.current = 1
    elif problem == "domain":
        worker.buffer.get_physical_domain_size = lambda: (2, 2)
    else:
        worker.peer_invalid = True
    with pytest.raises(RuntimeError, match=diagnostic):
        _verify(worker)
    assert len(worker.votes) == 1
    assert (worker.votes[0] == [0, 0, 0]) == (problem != "peer")


def test_per_worker_evidence_is_separate_from_shared_performance(worker, tmp_path, monkeypatch):
    from titaninfra.monitoring.lifecycle import resolve_lifecycle

    model = make_test_model_config(name="qwen3/debugmodel_moe", ep=2, ep_backend="deepep", cp=2, tp=2)
    train = make_test_train_config(
        data_loading="full_preload", dump_folder=str(tmp_path), enable_wandb=False, local_batch_size=2, seq_len=16
    )
    identity = resolve_lifecycle(train, inferred_task="sft")
    monkeypatch.setenv("TITANINFRA_RUN_IDENTITY", identity.to_json())
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("RANK", "5")
    with OrdinaryRunOutput(model, train, [], stage="sft", hf_ckpt_path=None, task_name=None) as output:
        training = SimpleNamespace(
            disable_accelerator_graphs=True,
            accelerator_graph_per_microbatch_group=False,
            preprocess_microbatch_groups_lazily=False,
        )
        output.trainer = SimpleNamespace(
            engine=worker.engine, config=SimpleNamespace(training=training), close=lambda: None
        )
        output.initialize_experiment(train)
        row = json.loads(output.worker_state.read_text())
        assert row["deepep_execution"]["global_rank"] == row["rank"] == 5
        assert row["performance"]["execution_source"] == "trainer_config"
        assert "ep_group_ranks" not in json.dumps(row["performance"])
