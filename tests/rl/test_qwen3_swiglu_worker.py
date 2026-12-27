"""Real CPU BF16 modules with stand-ins for the pinned vLLM worker and native op."""

import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

from titaninfra.rl.backends.vllm import qwen3_swiglu as adapter


def test_driver_does_not_import_worker_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from titaninfra.rl.backends.vllm.qwen3_swiglu import validate_receipt, WORKER_CLS
assert WORKER_CLS.endswith(".FusedSwiGLUWorker")
assert not {"torch", "vllm", "torchtitan_recipes"} & sys.modules.keys()
""",
        ],
        check=True,
    )


def _receipt():
    return dict(
        role="generator",
        rank=0,
        pid=19,
        device="cuda:1",
        refresh_count=2,
        observed=[
            dict(
                path=f"model.layers.{i}.mlp.act_fn", device="cuda:1", implementation="torchtitan::silu_and_mul", calls=3
            )
            for i in range(2)
        ],
    )


@pytest.mark.parametrize(
    "change",
    [
        {"path": "model.layers.0.mlp.act_fn"},
        {"device": "cuda:0"},
        {"implementation": "SiluAndMul"},
        {"calls": True},
        {"calls": 2},
    ],
)
def test_exact_receipt_identity_and_coverage(change):
    row = _receipt()
    adapter.validate_receipt(row, depth=2, require_calls=True)
    with pytest.raises(ValueError):
        adapter.validate_receipt(row, depth=3)
    row["observed"][1].update(change)
    with pytest.raises(ValueError):
        adapter.validate_receipt(row, depth=2)


def test_receipt_needs_new_calls_after_refresh():
    row = _receipt()
    for item in row["observed"]:
        item["calls"] = 0
    adapter.validate_receipt(row, depth=2)
    with pytest.raises(ValueError):
        adapter.validate_receipt(row, depth=2, require_calls=True)
    for bad in (
        dict(pid=False),
        dict(rank=1),
        dict(refresh_count=-1),
        dict(device="cpu"),
        dict(role="trainer"),
        dict(warmup_calls=True),
        dict(warmup_calls=-1),
    ):
        with pytest.raises(ValueError):
            adapter.validate_receipt({**row, **bad}, depth=2)


@pytest.fixture
def worker(monkeypatch):
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class Activation(nn.Module):
        def __init__(self):
            super().__init__()
            self._forward_method = self.forward_native

        def forward(self, x):
            return self._forward_method(x)

        @staticmethod
        def forward_native(x):
            gate, up = x.chunk(2, -1)
            return torch.nn.functional.silu(gate) * up

        forward_cuda = forward_native

    class Gate(nn.Linear):
        output_sizes = (8, 8)

    class Down(nn.Linear):
        pass

    class Method:
        pass

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = Gate(4, 16, bias=False, dtype=torch.bfloat16)
            self.down_proj = Down(8, 4, bias=False, dtype=torch.bfloat16)
            for part in (self.down_proj, self.gate_up_proj):
                part.tp_size = 1
                part.quant_method = Method()
            self.act_fn = Activation()

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_up_proj(x)))

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = MLP()

    class Decoder(nn.Module):
        start_layer, end_layer = 0, 2

        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Layer(), Layer()])

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = NS(
                num_hidden_layers=2,
                hidden_size=4,
                intermediate_size=8,
                hidden_act="silu",
                model_type="qwen3",
                vocab_size=32,
                tie_word_embeddings=True,
            )
            self.model = Decoder()
            self.model.embed_tokens = nn.Embedding(32, 4, dtype=torch.bfloat16)
            self.lm_head = nn.Linear(4, 32, bias=False, dtype=torch.bfloat16)
            self.lm_head.weight = self.model.embed_tokens.weight

    class Worker:
        device = torch.device("cpu")
        rank = 0
        updating = False

        def __init__(self):
            self.model = Model()
            self.vllm_config = NS(
                model_config=NS(dtype=torch.bfloat16, quantization=None, enforce_eager=True),
                parallel_config=NS(
                    tensor_parallel_size=1,
                    pipeline_parallel_size=1,
                    data_parallel_size=1,
                    prefill_context_parallel_size=1,
                    decode_context_parallel_size=1,
                ),
                compilation_config=NS(mode=NS(name="NONE"), cudagraph_mode=NS(name="NONE")),
                load_config=NS(load_format="safetensors"),
                lora_config=None,
                quant_config=None,
                speculative_config=None,
            )

        def load_model(self, *, load_dummy_weights):
            assert not load_dummy_weights

        def get_model(self):
            return self.model

        def compute_weight_checksums(self):
            return {
                name: w.detach().contiguous().view(torch.uint8).numpy().tobytes().hex()
                for name, w in self.model.named_parameters()
            }

        def has_incomplete_weight_update(self):
            return self.updating

        def reset_weights(self):
            with torch.no_grad():
                for p in self.model.parameters():
                    p.zero_()

        def start_weight_update(self):
            self.updating = True

        def update_weights(self, update_info):
            assert self.updating
            with torch.no_grad():
                next(self.model.parameters()).fill_(update_info["value"])

        def finish_weight_update(self):
            assert self.updating
            self.updating = False

        def reload_weights(self, weights_iterator, weights_path, is_checkpoint_format):
            if weights_path == "bad":
                raise RuntimeError("native failure")
            self.reload = (weights_iterator, weights_path, is_checkpoint_format)

        def compile_or_warm_up_model(self):
            # The vLLM 0.35 extensible KV cache sizes itself with scheduled forwards.
            for tokens in (4, 1, 0):
                self.execute_model(NS(scheduled_spec_decode_tokens={}, total_num_scheduled_tokens=tokens))
            return self.timings

        @torch.inference_mode()
        def execute_model(self, scheduler_output):
            x = torch.ones((scheduler_output.total_num_scheduled_tokens, 4), dtype=torch.bfloat16)
            if x.shape[0]:
                for layer in self.model.model.layers:
                    x = layer.mlp(x)
            return x

    def core(view):
        assert view.shape[1:] == (2, 8)
        return torch.nn.functional.silu(view[:, 0]) * view[:, 1]

    qwen = NS(
        Qwen3ForCausalLM=Model,
        Qwen3Model=Decoder,
        Qwen3DecoderLayer=Layer,
        Qwen3MLP=MLP,
        SiluAndMul=Activation,
        MergedColumnParallelLinear=Gate,
        RowParallelLinear=Down,
    )
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models", NS(qwen3=qwen))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.linear", NS(UnquantizedLinearMethod=Method))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", NS(Worker=Worker))
    monkeypatch.setitem(sys.modules, "torchtitan_recipes.overrides.fused_swiglu", NS(silu_and_mul_op=core))
    monkeypatch.setattr(adapter, "version", lambda name: "0.35.0")
    adapter.__getattr__.cache_clear()
    yield adapter.FusedSwiGLUWorker()
    adapter.__getattr__.cache_clear()


def test_worker_guards(worker):
    import torch

    with pytest.raises(ValueError):
        worker.load_model()
    worker.device = torch.device("cuda:0")  # metadata only
    adapter._validate_worker(worker)
    cfg = worker.vllm_config
    for obj, key, value in (
        (cfg, "speculative_config", object()),
        (cfg, "lora_config", object()),
        (cfg.model_config, "enforce_eager", False),
        (cfg.parallel_config, "tensor_parallel_size", 2),
        (cfg.load_config, "load_format", "dummy"),
        (cfg.model_config, "dtype", torch.float16),
        (cfg.compilation_config.mode, "name", "VLLM_COMPILE"),
    ):
        saved = getattr(obj, key)
        setattr(obj, key, value)
        with pytest.raises(ValueError):
            worker.load_model()
        setattr(obj, key, saved)
    with pytest.raises(ValueError, match="real"):
        worker.load_model(load_dummy_weights=True)


@pytest.fixture
def cpu(worker, monkeypatch):
    monkeypatch.setattr(adapter, "_validate_worker", lambda worker: None)
    return worker


def test_worker_reports_geometry_and_rechecks_tied_parameter_on_reload(cpu):
    import torch

    cpu.load_model()
    row = cpu.titaninfra_qwen3_swiglu()
    assert row["hidden_size"] == 4 and row["intermediate_size"] == 8
    assert row["tie_word_embeddings"] is True
    # Same values and storage with a distinct Parameter do not preserve the alias.
    cpu.model.lm_head.weight = torch.nn.Parameter(cpu.model.model.embed_tokens.weight.detach())
    with pytest.raises(ValueError, match="embedding"):
        cpu.titaninfra_qwen3_swiglu()
    with pytest.raises(ValueError, match="embedding"):
        cpu.reload_weights(weights_path="fresh")
    with pytest.raises(RuntimeError, match="incomplete"):
        cpu.titaninfra_qwen3_swiglu()


def test_untied_worker_needs_independent_embedding_and_head(cpu):
    import torch

    cpu.model.config.tie_word_embeddings = False
    with pytest.raises(ValueError, match="embedding"):
        cpu.load_model()
    cpu.model.lm_head.weight = torch.nn.Parameter(cpu.model.model.embed_tokens.weight.detach().clone())
    cpu.load_model()
    assert cpu.titaninfra_qwen3_swiglu()["tie_word_embeddings"] is False
    # A coherent new layout still cannot change the contract of a loaded worker.
    cpu.model.config.tie_word_embeddings = True
    cpu.model.lm_head.weight = cpu.model.model.embed_tokens.weight
    with pytest.raises(ValueError, match="Changed Qwen3 embedding tie"):
        cpu.reload_weights(weights_path="changed")


def test_native_retie_survives_reload_without_rewriting_hf_config(cpu):
    import torch

    # vLLM 0.35 loads both copies and re-ties the Parameter without
    # changing the temporary HF config flag back to True.
    cpu.model.config.tie_word_embeddings = False
    cpu.vllm_config.model_config.word_embeddings_untied_by_checkpoint = True
    cpu.model._word_embeddings_tie_checked = True
    cpu.load_model()
    cpu.reload_weights(weights_path="fresh")
    assert cpu.model.config.tie_word_embeddings is False
    assert cpu.titaninfra_qwen3_swiglu()["tie_word_embeddings"] is True
    cpu.start_weight_update()
    cpu.model.lm_head.weight = torch.nn.Parameter(cpu.model.model.embed_tokens.weight.detach().clone())
    with pytest.raises(ValueError, match="embedding"):
        cpu.finish_weight_update()
    with pytest.raises(RuntimeError, match="incomplete"):
        cpu.titaninfra_qwen3_swiglu()


@pytest.mark.parametrize(
    "damage", ["unchecked", "independent", "storage_only", "flag_type", "hf_type", "contradiction"]
)
def test_native_retie_requires_checked_shared_parameter(cpu, damage):
    import torch

    cpu.model.config.tie_word_embeddings = damage == "contradiction"
    if damage == "hf_type":
        cpu.model.config.tie_word_embeddings = 0
    cpu.vllm_config.model_config.word_embeddings_untied_by_checkpoint = 1 if damage == "flag_type" else True
    cpu.model._word_embeddings_tie_checked = damage != "unchecked"
    if damage in {"independent", "storage_only"}:
        embedding = cpu.model.model.embed_tokens.weight.detach()
        cpu.model.lm_head.weight = torch.nn.Parameter(embedding.clone() if damage == "independent" else embedding)
    with pytest.raises(ValueError, match="embedding"):
        cpu.load_model()


def test_scheduled_kv_sizing_is_separate_from_served_calls(cpu):
    cpu.load_model()
    cpu.timings = object()
    assert cpu.compile_or_warm_up_model() is cpu.timings
    ready = cpu.titaninfra_qwen3_swiglu()
    assert ready["warmup_calls"] == 2 and ready["refresh_count"] == 0
    assert [row["calls"] for row in ready["observed"]] == [0, 0]
    with pytest.raises(ValueError):
        adapter.validate_receipt(ready, depth=2, require_calls=True)
    cpu.execute_model(NS(scheduled_spec_decode_tokens={}, total_num_scheduled_tokens=1))
    with pytest.raises(RuntimeError, match="warmup"):
        cpu.compile_or_warm_up_model()
    assert [row["calls"] for row in cpu.titaninfra_qwen3_swiglu()["observed"]] == [1, 1]
    cpu.reload_weights(weights_path="fresh")
    refreshed = cpu.titaninfra_qwen3_swiglu()
    assert refreshed["warmup_calls"] == 2 and refreshed["refresh_count"] == 1
    assert [row["calls"] for row in refreshed["observed"]] == [0, 0]


@pytest.mark.parametrize("prior", ["served", "reloaded"])
def test_warmup_cannot_hide_a_request_or_reload(cpu, prior):
    cpu.load_model()
    if prior == "served":
        cpu.execute_model(NS(scheduled_spec_decode_tokens={}, total_num_scheduled_tokens=1))
    else:
        cpu.reload_weights(weights_path="fresh")
    before = cpu.titaninfra_qwen3_swiglu()
    with pytest.raises(RuntimeError, match="warmup"):
        cpu.compile_or_warm_up_model()
    assert cpu.titaninfra_qwen3_swiglu() == before


def test_failed_kv_sizing_invalidates_worker(cpu):
    cpu.load_model()
    # Fail the parent method after both scheduled forwards.
    with pytest.raises(AttributeError, match="timings"):
        cpu.compile_or_warm_up_model()
    with pytest.raises(RuntimeError, match="incomplete"):
        cpu.titaninfra_qwen3_swiglu()


def test_digest_extension_and_scheduled_calls_survive_native_refresh(cpu, monkeypatch):
    import torch

    pytest.importorskip("starlette")
    from titaninfra.rl.backends.vllm.digest_extension import DigestWorker

    cls = type(cpu)
    # vLLM WorkerWrapperBase injects the existing extension by this exact rule.
    assert not any(hasattr(cls, attr) for attr in dir(DigestWorker) if not attr.startswith("__"))
    cls.__bases__ += (DigestWorker,)
    cpu.model_runner = cpu
    cpu._weight_checksum_prefix = lambda: "dp0:pp0:pcp0:tp0:"
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.model_loader.weight_checksum",
        NS(_weights=lambda model: model.named_parameters()),
    )
    before = cpu.titaninfra_checksums(None)
    sample = [cpu._weight_checksum_prefix() + next(iter(before))]
    sampled = cpu.titaninfra_checksums(sample)
    assert list(sampled) == sample
    modules = list(cpu.model.named_modules())
    prompt = NS(scheduled_spec_decode_tokens={}, total_num_scheduled_tokens=5)
    expected = super(cls, cpu).execute_model(prompt)
    cpu.load_model()
    assert list(cpu.model.named_modules()) == modules and cpu.titaninfra_checksums(None) == before
    assert cpu.titaninfra_checksums(sample) == sampled
    with torch.no_grad():
        cpu.model.model.layers[0].mlp.act_fn(torch.ones((2, 16), dtype=torch.bfloat16))  # profile
    cpu.execute_model(NS(scheduled_spec_decode_tokens={}, total_num_scheduled_tokens=0))

    def inspect(refresh_count, calls):
        data = cpu.titaninfra_qwen3_swiglu()
        assert data["refresh_count"] == refresh_count
        assert [row["calls"] for row in data["observed"]] == [calls, calls]

    inspect(0, 0)
    torch.testing.assert_close(cpu.execute_model(prompt), expected, rtol=0, atol=0)
    cpu.execute_model(NS(scheduled_spec_decode_tokens={}, total_num_scheduled_tokens=1))
    inspect(0, 2)
    cpu.start_weight_update()
    cpu.update_weights({"value": 1})
    with pytest.raises(RuntimeError, match="incomplete"):
        cpu.titaninfra_qwen3_swiglu()
    cpu.finish_weight_update()
    assert before != cpu.titaninfra_checksums(None) and list(cpu.model.named_modules()) == modules
    assert cpu.titaninfra_checksums(sample) != sampled
    inspect(1, 0)
    cpu.execute_model(prompt)
    inspect(1, 1)
    cpu.reload_weights(weights_path="fresh", is_checkpoint_format=False)
    assert cpu.reload == (None, "fresh", False)
    inspect(2, 0)
    with pytest.raises(RuntimeError, match="native failure"):
        cpu.reload_weights(weights_path="bad")
    with pytest.raises(RuntimeError, match="incomplete"):
        cpu.execute_model(prompt)


@pytest.mark.parametrize("bad", ["alias", "storage", "dispatch", "shape"])
def test_rejects_last_layer_before_mutating_first(cpu, bad):
    first, last = [layer.mlp for layer in cpu.model.model.layers]
    if bad == "alias":
        last.act_fn = first.act_fn
    elif bad == "storage":
        last.down_proj.weight = first.down_proj.weight
    elif bad == "dispatch":
        last.act_fn._forward_method = lambda x: x
    else:
        last.gate_up_proj.output_sizes = (7, 9)
    with pytest.raises(ValueError):
        cpu.load_model()
    assert first.act_fn._forward_method is first.act_fn.forward_native


def test_readback_and_refresh_reject_lost_binding(cpu):
    cpu.load_model()
    act = cpu.model.model.layers[1].mlp.act_fn
    act._forward_method = act.forward_native
    with pytest.raises(ValueError, match="binding"):
        cpu.titaninfra_qwen3_swiglu()
    cpu.start_weight_update()
    with pytest.raises(ValueError, match="binding"):
        cpu.finish_weight_update()
    with pytest.raises(RuntimeError, match="incomplete"):
        cpu.titaninfra_qwen3_swiglu()


def test_missing_scheduled_call_is_fatal(cpu):
    cpu.load_model()
    cpu.model.model.layers[0].mlp.forward = lambda x: x
    with pytest.raises(RuntimeError, match="one fused"):
        cpu.execute_model(NS(scheduled_spec_decode_tokens={}, total_num_scheduled_tokens=2))


def test_checker_reset_requires_refresh_and_speculative_execution_is_rejected(cpu):
    cpu.load_model()
    with pytest.raises(ValueError, match="speculative"):
        cpu.execute_model(NS(scheduled_spec_decode_tokens={"r": [1]}, total_num_scheduled_tokens=2))
    cpu.reset_weights()
    assert not any(w.count_nonzero() for w in cpu.model.parameters())
    with pytest.raises(RuntimeError, match="incomplete"):
        cpu.titaninfra_qwen3_swiglu()
    cpu.start_weight_update()
    cpu.update_weights({"value": 2})
    cpu.finish_weight_update()
    assert cpu.titaninfra_qwen3_swiglu()["refresh_count"] == 1


def test_bf16_layout_and_aliasing_are_checked_in_the_call(cpu):
    import torch

    cpu.load_model()
    act = cpu.model.model.layers[0].mlp.act_fn
    x = torch.ones((2, 16), dtype=torch.bfloat16)
    for bad in (x.float(), x[:, :8], x.repeat(1, 2)[:, ::2], x.clone().requires_grad_()):
        with pytest.raises(ValueError, match="gate/up"):
            act(bad)
    act._forward_method.core = lambda view: view[:, 0]
    with pytest.raises(ValueError, match="output"):
        act(x)
    with pytest.raises(ValueError, match="binding"):
        cpu.titaninfra_qwen3_swiglu()
