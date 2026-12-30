"""Grain must preserve the native Qwen3 projections, remat policy and activation binding."""

import json
from types import SimpleNamespace

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import ClusterConfig, FusedSwiGLU, KernelConfig, StreamConfig, preflight
from titaninfra.config._kernels import validate_kernel_selection

_UP = "feed_forward.w13.linear"
_DOWN = "feed_forward.w2.linear"


def _model(**options):
    return make_test_model_config(
        name="qwen3/debugmodel",
        attn_mask_type="block_causal",
        ac_mode="selective",
        kernels=KernelConfig(overrides=(FusedSwiGLU(),)),
        **options,
    )


def _train():
    return make_test_train_config(
        steps=2, local_batch_size=2, global_batch_size=2, seq_len=64, shuffle=False,
        scheduler={"warmup_steps": 1},
    )


def test_grain_plan_resolves_native_component_but_keeps_execution_pending():
    train = _train().model_copy(update={"global_batch_size": 4})
    model = _model(compile=True, local_compile_regions=["rope"], ac_recompute_regions=[_UP])
    cluster = ClusterConfig(gpus_per_node=2)
    plan = preflight(model=model, train=train, cluster=cluster)
    candidate = plan.require_valid()
    assert candidate.inputs.kind == "grain" and candidate.inputs.token_target == 256
    assert candidate.mesh.dp == 2
    (item,) = plan.explain(model=model, train=train).compilation.kernel_overrides
    assert item.requested == "fused_swiglu" and item.status == "pending"
    assert item.paths == tuple(f"layers.{i}.feed_forward.activation_fn" for i in range(8))


@pytest.mark.parametrize(
    "options",
    [{"tp": 2}, {"pp": 2, "num_pp_microbatches": 2}, {"cp": 2}, {"attn_backend": "varlen"}],
)
def test_grain_override_rejects_unverified_layouts_even_before_loading(options):
    model = _model(**options)
    with pytest.raises(ValueError, match="Grain FusedSwiGLU"):
        validate_kernel_selection(model, _train())


def _batch(tmp_path, model, train, spec):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from tests.test_grain_unified_mix import build
    from titaninfra.engine.grain import loaders

    backend = Tokenizer(models.WordLevel({"[PAD]": 0, "x": 1, "y": 2}, unk_token="[PAD]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]").save_pretrained(tmp_path)
    path = tmp_path / "train.jsonl"
    with path.open("w") as out:
        for i, word in enumerate(("x", "y", "x", "y")):
            out.write(json.dumps({"id": i, "text": " ".join([word] * 65)}) + "\n")
    source = StreamConfig(local=str(path), stream_id="text", family="qwen3", add_bos_eos=False, pack_strategy="no_pack")
    cfg, validator = loaders([source], train, model, spec, tmp_path)
    assert validator is None
    with build(cfg, train.seq_len, train.local_batch_size) as loader:
        update = loader.prepare_step()
        assert (update.gas, update.global_input_tokens, update.global_loss_tokens) == (1, 128, 128)
        batch = next(iter(loader))
        assert batch.input.tolist() == batch.labels.tolist() == [1] * 64 + [2] * 64
        assert batch.positions.tolist() == list(range(64)) * 2
        loader.commit(update.step)
    return batch


@pytest.mark.parametrize("save_gate_up", [False, True])
def test_grain_collation_and_trainer_bind_same_remat_regions(tmp_path, save_gate_up):
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from torchtitan_recipes.overrides.fused_swiglu import FusedSwiGLU as Activation

    from tests.training_controls import build_ordinary_config

    train = _train()
    model = _model(
        compile=True,
        local_compile_regions=["rope"],
        ac_save_regions=[_UP] if save_gate_up else [_DOWN],
    )
    cfg = build_ordinary_config(model, train)
    assert cfg.model.local_compile.regions == ["rope"]
    assert cfg.training.num_tokens_per_train_step == -1
    assert cfg.override.imports == []  # No second pass over the trainer config.
    _batch(tmp_path, model, train, cfg.model)
    with torch.device("meta"):
        decoder = cfg.model.build()
    cfg.activation_remat.apply(decoder)
    assert len(decoder.layers) == 8
    for block in decoder.layers.values():
        ff = block.feed_forward
        assert type(ff.activation_fn) is Activation
        assert ff.w13.remat_should_recompute("linear") is not save_gate_up
        assert ff.w2.remat_should_recompute("linear") is save_gate_up


@pytest.mark.cuda
@pytest.mark.parametrize("recompute", [False, True])
def test_cuda_grain_activation_matches_reference_through_backward(tmp_path, recompute):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires one CUDA device with the upstream Triton implementation")
    from tests.training_controls import build_ordinary_config
    from titaninfra.engine.kernel_binding import observe_kernel_overrides

    train = _train()
    model = _model(dtype="fp32", ac_recompute_regions=[_UP if recompute else _DOWN])
    cfg = build_ordinary_config(model, train)
    batch = _batch(tmp_path, model, train, cfg.model)
    control = build_ordinary_config(model.model_copy(update={"kernels": KernelConfig()}), train)
    device = torch.device("cuda", torch.cuda.current_device())
    reference = control.model.build().to(device)
    reference.init_states()
    candidate = cfg.model.build().to(device)
    candidate.init_states()
    candidate.load_state_dict(reference.state_dict(), strict=True)
    engine = SimpleNamespace(
        model_parts=[candidate], model_config=cfg.model, device=device,
        parallelism_context=SimpleNamespace(pp_enabled=False),
    )
    receipt = observe_kernel_overrides(engine, rank=0)
    assert len(receipt["observed"]) == len(candidate.layers)

    def backward(decoder, config):
        pos = batch.positions.to(device)
        config.activation_remat.apply(decoder)
        logits = decoder(batch.input.to(device), pos, decoder._get_attention_metadata(pos))
        loss = torch.nn.functional.cross_entropy(logits.float(), batch.labels.to(device))
        loss.backward()
        gradients = {name: p.grad for name, p in decoder.named_parameters()}
        assert all(g is not None for g in gradients.values())
        return loss.detach(), gradients

    expected = backward(reference, control)
    actual = backward(candidate, cfg)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-6)
