"""Per-document router loss on the real Grain step and TorchTitan backwards."""

import json
from types import SimpleNamespace as NS

import pytest
import torch
import torch.nn.functional as F

from tests import test_moe_aux_loss as aux
from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from tests.test_grain_unified_mix import build
from titaninfra.config import StreamConfig
from titaninfra.config._execution import resolve_execution
from titaninfra.config._grain import validate_grain_decoder
from titaninfra.engine import grain
from titaninfra.engine._pretrain_helpers import _build_optimizer_config, build_and_inject_data_metrics
from titaninfra.engine.pretrain import _wire_grain_loss
from titaninfra.models import deepseek_v3, deepseek_v4


def _model(family="deepseek_v3", **changes):
    fields = dict(name=f"{family}/debugmodel", moe_aux_loss_coeff=0.13, attn_mask_type="block_causal")
    fields.update(changes)
    if fields["moe_aux_loss_coeff"] is None:
        del fields["moe_aux_loss_coeff"]
    return make_test_model_config(**fields)


@pytest.mark.parametrize("change", [{"attn_mask_type": "causal"}, {"compile": True}, {"ep": 2}])
def test_unsupported_layout_rejected_before_data_even_without_graphs(change):
    model = _model(**change)
    train = recipe(accelerator_graph="off")
    for validate in (lambda: resolve_execution(train, model), lambda: validate_grain_decoder(model, train)):
        with pytest.raises(ValueError, match="moe_aux_loss_coeff"):
            validate()


@pytest.mark.parametrize("mask", ["causal", "block_causal"])
@pytest.mark.parametrize("coefficient", [None, 0.0, 0.13])
def test_single_document_varlen_probe_does_not_admit_grain_sources(tmp_path, mask, coefficient):
    model = _model(attn_backend="varlen", attn_mask_type=mask, moe_aux_loss_coeff=coefficient)
    train = recipe(accelerator_graph="off")
    spec = deepseek_v3.model_registry("debugmodel", attn_backend="varlen")
    with pytest.raises(ValueError, match="block_causal Flex"):
        validate_grain_decoder(model, train)
    for legacy in (False, True):
        with pytest.raises(ValueError, match="block_causal Flex"):
            grain.loaders([], train, model, spec, tmp_path, preload_v2=legacy)


@pytest.mark.parametrize("coefficient", [None, 0.0, 0.13])
def test_transformed_routers_checked_before_opening_source(tmp_path, coefficient):
    train = recipe()
    model = _model(moe_aux_loss_coeff=coefficient)
    assert validate_grain_decoder(model, train) == "sequence_aux"
    with pytest.raises(ValueError, match="block_causal"):
        validate_grain_decoder(model.model_copy(update={"attn_mask_type": "causal"}), train)
    assert resolve_execution(train, model).mode == "off"
    spec = deepseek_v3.model_registry("debugmodel")
    tail = spec.layers[-1].feed_forward
    tail.routed_experts.token_dispatcher.num_experts += 1
    with pytest.raises(ValueError, match="token_dispatcher.num_experts"):
        grain.loaders([], train, model, spec, tmp_path)
    tail.routed_experts.token_dispatcher.num_experts -= 1
    tail.router.aux_loss = torch.nn.Identity()
    with pytest.raises(ValueError, match="duplicate the native router"):
        grain.loaders([], train, model, spec, tmp_path)
    with pytest.raises(ValueError, match="document-causal MLA"):
        grain.loaders([], train, model, deepseek_v3.model_registry("debugmodel", attn_backend="varlen"), tmp_path)
    with pytest.raises(ValueError, match="hash routing tables"):
        v4 = _model("deepseek_v4", moe_aux_loss_coeff=coefficient)
        grain.loaders([], train, v4, deepseek_v4.model_registry("debugmodel"), tmp_path)


def _loader(tmp_path, train, model, *, weighted=True):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    path = tmp_path / "samples.jsonl"
    if not path.exists():
        backend = Tokenizer(WordLevel({token: i for i, token in enumerate("abcde")}))
        backend.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="e").save_pretrained(tmp_path)
        # Two documents in the first row and one in the shorter last row.
        samples = ("a b", "c d e", "d a b c")
        path.write_text("".join(json.dumps({"id": i, "text": s}) + "\n" for i, s in enumerate(samples)))
    stream = StreamConfig(local=str(path), choose=3, add_bos_eos=False, pack_strategy="hard_truncate")
    spec = deepseek_v3.model_registry("debugmodel")
    cfg, _ = grain.loaders([stream], train, model, spec, tmp_path, saved_weighted=True if weighted else ...)
    return build(cfg, train.seq_len)


def _trainer(monkeypatch, loader, train, model, *, use_scores=False):
    # use_scores connects CE to the gate to exercise the zero-weight controls.
    # Otherwise every gate gradient must come from the router objective.
    engine, router, head = aux.TestEngineWiring._engine(
        monkeypatch, model.family, None, chunked=train.chunked_loss, train=train, use_scores=use_scores
    )
    ctx = engine.parallelism_context
    ctx.dp_shard = ctx.dp_replicate = ctx.cp = 1
    ctx.dp_replicate_enabled = ctx.pp_enabled = False
    engine.config.parallelism = NS(fsdp_defer_gradient_reduction=False)
    engine.config.training = NS(
        disable_accelerator_graphs=True,
        preprocess_microbatch_groups_lazily=train.chunked_loss,
        num_tokens_per_microbatch_per_dp_rank=train.seq_len,
    )
    engine.config.sdc_replayer = engine.config.dist_moe_runtime = None
    engine._accelerator_graph_per_microbatch_group_enabled = False
    engine._initialize_forward_backward()
    engine.num_completed_steps = engine.ntokens_seen = 0
    engine.device = torch.device("cpu")
    engine.max_num_documents = None
    engine.preprocess_inputs_kwargs = {}
    engine.garbage_collector = NS(run=lambda step: None)
    engine.flops_estimator = lambda batch: 0
    engine.checkpointer = NS(load_only=True)
    engine.model_parts[0].lm_head = head
    params = list(engine.model_parts[0].parameters())
    adam = _build_optimizer_config(train, [], model_config=model).build(model_parts=engine.model_parts)
    engine.optim = NS(
        _is_first_step_call=False,
        parallelism_context=ctx,
        zero_grad=adam.zero_grad,
        optimizers=adam,
        lr_schedulers=NS(step=lambda: None),
        ema=None,
        parameters=params,
        gradient_clipper=NS(clip_grad_norm_=lambda p, m, **kw: torch.nn.utils.clip_grad_norm_(p, m)),
        config=NS(max_norm=100.0),
    )

    def preprocess(batch, **kwargs):
        x = F.one_hot(batch["input"].long(), 16).float().requires_grad_(torch.is_grad_enabled())
        return x, batch["labels"], {k: batch[k] for k in ("positions", "padding_mask")}, batch.get("loss_kwargs", {})

    engine.model_parts[0].preprocess_inputs = preprocess
    trainer = NS(
        engine=engine,
        validator=NS(),
        dataloader=loader,
        metrics_processor=NS(scalars_enabled=False),
    )
    _wire_grain_loss(trainer, loader.weighted, loader.weighted)
    build_and_inject_data_metrics(trainer, train, loader.cfg.streams, model)
    return trainer, router, head


@pytest.mark.parametrize("chunked", [False, True])
def test_packed_grain_update_and_validation_match_independent_reference(tmp_path, monkeypatch, chunked):
    torch.manual_seed(31)
    train = recipe(
        seq_len=4,
        shuffle=False,
        grain_budget_policy="cumulative",
        grain_end_policy="strict",
        optimizer={"implementation": "for-loop"},
        chunked_loss=chunked,
        loss_num_chunks=2 if chunked else 1,
    )
    model = _model()
    with _loader(tmp_path, train, model) as loader:
        trainer, router, head = _trainer(monkeypatch, loader, train, model)
        engine = trainer.engine
        gate = router.gate.weight.detach().clone().requires_grad_()
        update = loader.prepare_step()
        assert update.gas == 2 and update.global_loss_tokens == 7
        first, last = loader.batches
        assert first.positions.tolist() == [0, 1, 0, 1]
        assert last.positions.tolist() == [0, 1, 2, -1]
        # Independent per-document means followed by an equal mean over
        # microbatches, preserving the historical GAS normalization.
        terms, ce = [], 0
        for batch, docs in ((first, ((0, 2), (2, 4))), (last, ((0, 3),))):
            x = F.one_hot(batch.input.long(), 16).float()
            ce = ce + F.cross_entropy(head(x), batch.labels, reduction="sum")
            scores = F.linear(x, gate).sigmoid()
            probs = scores / scores.sum(-1, keepdim=True)
            losses = []
            for start, stop in docs:
                ids = scores[start:stop].topk(2).indices
                hits = F.one_hot(ids, num_classes=8).float().mean((0, 1))
                losses.append(8 * (hits * probs[start:stop].mean(0)).sum())
            terms.append(torch.stack(losses).mean())
        expected = ce / 7 + 0.13 * torch.stack(terms).mean()
        gate_grad, head_grad = torch.autograd.grad(expected, (gate, head.weight))
        grain.dense_step(trainer, iter(loader), update, {})
        loader.commit(update.step)
        torch.testing.assert_close(engine.loss, expected)
        torch.testing.assert_close(router.gate.weight.grad, gate_grad)
        torch.testing.assert_close(head.weight.grad, head_grad)
        assert gate_grad.abs().sum() > 0 and not torch.equal(router.gate.weight, gate)
        assert engine.num_completed_steps == 1 and loader.prepare_step() is None

        # A weighted validator must not read or mutate the training captures.
        decoder = engine.model_parts[0].eval()
        with torch.no_grad():
            loss, count = grain.eval_loss(
                decoder,
                last.as_input_dict(),
                trainer.validator.loss_fn,
                engine.parallelism_context,
                engine.config.parallelism,
            )
            x = F.one_hot(last.input.long(), 16).float()
            assert count == 3
            assert loss == pytest.approx(F.cross_entropy(head(x), last.labels, reduction="sum").item())
        assert engine._moe_aux_plugin._captures == [None]
        engine._moe_aux_plugin.remove_hooks()


def test_mla_mask_and_router_share_grain_document_boundaries(tmp_path, monkeypatch):
    # Inspect the mask predicate built by MLA before the GPU BlockMask compiler.
    from torchtitan.models.common.attention import attention

    from titaninfra.monitoring.moe_aux_loss import MoEAuxLossPlugin

    monkeypatch.setattr(attention, "create_attention_mask", lambda mask, *args, **kwargs: mask)
    mla = deepseek_v3.model_registry("debugmodel").layers[-1].attention.inner_attention
    train = recipe(seq_len=4, shuffle=False, grain_budget_policy="cumulative", grain_end_policy="strict")
    with _loader(tmp_path, train, _model(), weighted=False) as loader:
        assert not loader.causal_rows
        update = loader.prepare_step()
        iterator = iter(loader)
        batches = [next(iterator) for _ in range(update.gas)]
        positions = torch.cat([b.positions for b in batches])
        padding = torch.cat([b.padding_mask for b in batches])
        assert positions.tolist() == [0, 1, 0, 1, 0, 1, 2, -1]
        plugin = MoEAuxLossPlugin([], 0.13, aux_scope="sequence")
        plugin.set_positions(positions, padding)
        docs = plugin._build_seq_ids()
        assert docs.tolist() == [0, 0, 1, 1, 2, 2, 2, -1]
        mask = mla.build_attention_metadata(positions, padding_mask=padding)
        q, k = torch.meshgrid(torch.arange(7), torch.arange(8), indexing="ij")
        allowed = mask(torch.tensor(0), torch.tensor(0), q, k)
        assert torch.equal(allowed, (docs[q] == docs[k]) & (q >= k))
        loader.commit(update.step)


@pytest.mark.parametrize("chunked", [False, True])
def test_omitted_and_zero_use_same_grain_rows_and_adamw_as_positive(tmp_path, monkeypatch, chunked):
    from torchtitan.components.optim import AdamW

    train = recipe(
        seq_len=4,
        shuffle=False,
        grain_budget_policy="cumulative",
        grain_end_policy="strict",
        optimizer={"implementation": "for-loop"},
        chunked_loss=chunked,
        loss_num_chunks=2 if chunked else 1,
    )
    results = {}
    with _loader(tmp_path, train, _model(), weighted=False) as loader:
        initial = loader.state_dict()
    for coeff in (None, 0.0, 0.13):
        model = _model(moe_aux_loss_coeff=coeff)
        with _loader(tmp_path, train, model, weighted=False) as loader:
            loader.load_state_dict(initial)
            torch.manual_seed(31)
            trainer, router, head = _trainer(monkeypatch, loader, train, model, use_scores=True)
            engine = trainer.engine
            update = loader.prepare_step()
            assert update.gas == 2 and update.global_loss_tokens == 7
            grain.dense_step(trainer, iter(loader), update, {})
            loader.commit(update.step)
            (adam,) = engine.optim.optimizers.optimizers
            assert isinstance(adam, AdamW)
            assert set(adam.state) == {router.gate.weight, head.weight}
            assert all(state["step"].item() == 1 for state in adam.state.values())
            assert router.gate.weight.grad.abs().sum() > 0
            assert (engine._moe_aux_plugin is not None) == bool(coeff)
            if engine._moe_aux_plugin is not None:
                engine._moe_aux_plugin.remove_hooks()
            else:
                assert not router._forward_hooks and not router.gate._forward_hooks
            results[coeff] = (
                loader.state_dict(),
                engine.loss,
                router.gate.weight.grad,
                router.gate.weight,
                head.weight,
            )
    omitted, disabled, active = results[None], results[0.0], results[0.13]
    assert omitted[0] == disabled[0] == active[0]
    torch.testing.assert_close(omitted[1:], disabled[1:], rtol=0, atol=0)
    assert active[1] > disabled[1]
    assert not torch.equal(active[2], disabled[2])
    # The independent auxiliary branch has no gradient to the LM head.
    torch.testing.assert_close(active[4], disabled[4], rtol=0, atol=0)
