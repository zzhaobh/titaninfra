"""Dense Llama3 Grain admission, real tokenization, model inputs and native DCP on CPU."""

import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.attention import FlexInnerAttention, VarlenInnerAttention
from transformers import PreTrainedTokenizerFast

from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.test_grain_unified_mix import build
from titaninfra.config import ClusterConfig, ResolutionPolicy, StreamConfig, preflight
from titaninfra.config._grain import validate_grain_decoder
from titaninfra.engine import grain
from titaninfra.engine.pretrain import build_model_spec
from titaninfra.models.llama3 import Llama3Model

_ROOT = Path(__file__).parent / "fixtures/tokenizers/llama3"
_WIDTH = 64


@pytest.fixture(scope="module")
def tokenizer():
    tok = PreTrainedTokenizerFast.from_pretrained(str(_ROOT), local_files_only=True)
    assert (tok.bos_token_id, tok.eos_token_id) == (128000, 128009)
    return tok


def _model(backend="flex", flavor="1B", **options):
    return make_test_model_config(
        name=f"llama3/{flavor}", attn_backend=backend, attn_mask_type="block_causal", dp_shard=1, **options
    )


def _messages(root, copies=1):
    path = root / "chat.jsonl"
    rows = [
        [dict(role="user", content="Question"), dict(role="assistant", content=body)]
        for body in (" answer ", "another reply")
    ]
    path.write_text("".join(json.dumps(dict(messages=m, id=i)) + "\n" for i, m in enumerate(rows * copies)))
    return StreamConfig(local=str(path), stream_id="chat", data_type="messages", pack_strategy="full_sample"), rows


@pytest.mark.parametrize("backend", ["flex", "varlen"])
def test_llama_pretrain_text_resumes_the_next_split_document_from_dcp(tmp_path, tokenizer, backend):
    model = _model(backend)
    train = recipe(steps=3, seq_len=_WIDTH, global_batch_size=1, shuffle=False)
    inputs = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=1)).require_valid().inputs
    assert (inputs.kind, inputs.token_target) == ("grain", _WIDTH)
    spec = build_model_spec(model, train)
    assert isinstance(spec, Llama3Model.Config) and spec.enable_weight_tying
    assert spec.vocab_size == spec.tok_embeddings.num_embeddings == spec.lm_head.out_features == 128256
    assert spec.max_context_length == _WIDTH and len(spec.layers) == 16
    attention = FlexInnerAttention if backend == "flex" else VarlenInnerAttention
    assert all(isinstance(layer.attention.inner_attention, attention.Config) for layer in spec.layers)

    texts = [" x" * 16, " y" * 76, " z" * 97]
    path = tmp_path / "text.jsonl"
    path.write_text("".join(json.dumps(dict(text=text)) + "\n" for text in texts))
    stream = StreamConfig(local=str(path), stream_id="book")
    tokens = []
    for text in texts:
        tokens.extend(
            [tokenizer.bos_token_id, *tokenizer.encode(text, add_special_tokens=False), tokenizer.eos_token_id]
        )
    assert len(tokens) == 3 * (_WIDTH + 1)

    def advance(loader, step):
        raw = tokens[step * (_WIDTH + 1) : (step + 1) * (_WIDTH + 1)]
        positions = []
        for token in raw[:-1]:
            positions.append(0 if not positions or token == tokenizer.bos_token_id else positions[-1] + 1)
        unit = loader.prepare_step()
        batch = next(iter(loader))
        assert unit.step == step and unit.global_input_tokens == unit.global_loss_tokens == _WIDTH
        assert batch.input.tolist() == raw[:-1] and batch.labels.tolist() == raw[1:]
        assert batch.positions.tolist() == positions and not batch.padding_mask.any()
        loader.commit(step)
        return unit

    cfg, _ = grain.loaders([stream], train, model, spec, _ROOT)
    assert cfg.streams[0].family == cfg.streams[0].tokenizer_name == cfg.processors[0].family == "llama3"
    with build(cfg) as reference:
        advance(reference, 0)
        saved = json.loads(reference.state_dict()["data_plan"])
        assert saved["planner"]["state"]["positions"]["book"] == [1, 47]
        checkpoint = tmp_path / "step-1"
        metadata = dcp.save({"dataloader": reference}, checkpoint_id=checkpoint, no_dist=True)
        assert set(metadata.state_dict_metadata) == {"dataloader.data_plan"}
        restored_cfg, _ = grain.loaders([stream], train, model, spec, _ROOT, **grain.resume_options(saved, train))
        with build(restored_cfg) as restored:
            dcp.load({"dataloader": restored}, checkpoint_id=checkpoint, no_dist=True)
            for step in (1, 2):
                assert advance(restored, step) == advance(reference, step)
                assert restored.state_dict() == reference.state_dict()
            assert restored.prepare_step() is None
    with build(cfg) as fresh:
        before = fresh.state_dict()
        with pytest.raises(ValueError, match="data_plan"):
            fresh.load_state_dict({"token_loader_version": 1, "world_size": 1, "yielded": 1})
        assert fresh.state_dict() == before


@pytest.mark.parametrize("backend", ["flex", "varlen"])
def test_llama_sft_real_documents_and_attention_boundaries(tmp_path, tokenizer, backend, mtp_mesh):
    stream, rows = _messages(tmp_path)
    stream = stream.model_copy(update={"choose": len(rows)})
    model = _model(backend)
    train = recipe(seq_len=_WIDTH, global_batch_size=1, grain_budget_policy="cumulative", shuffle=False)
    spec = build_model_spec(model, train)
    cfg, _ = grain.loaders([stream], train, model, spec, _ROOT)
    assert cfg.varlen == (backend == "varlen")
    # Use the fixture's HF template independently of Grain. Its trailing
    # assistant header is part of the wire but must never earn loss.
    ids, labels, positions = [], [], []
    tail = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    for messages in rows:
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        answer = messages[-1]["content"].strip() + "<|eot_id|>"
        assert rendered.endswith(answer + tail)
        doc, reply, prompt = [tokenizer.encode(t, add_special_tokens=False) for t in (rendered, answer, tail)]
        start = len(doc) - len(reply) - len(prompt)
        assert doc[start:] == reply + prompt
        ids.extend(doc)
        positions.extend(range(len(doc)))
        labels.extend([-100] * start + reply + [-100] * len(prompt))
    n = len(ids) - 1
    split = positions.index(0, 1)
    assert n < _WIDTH and positions.count(0) == 2
    with build(cfg) as loader:
        unit = loader.prepare_step()
        raw = next(iter(loader))
        view = grain.model_batch(raw, loader)
        assert unit.global_input_tokens == n and unit.global_trajectories == 2
        assert view.input[:n].tolist() == ids[:-1]
        assert view.labels.tolist() == labels[1:] + [-100] * (_WIDTH - n)
        assert view.padding_mask.tolist() == [False] * n + [True] * (_WIDTH - n)
        assert raw.positions.tolist() == positions[:-1] + [-1] * (_WIDTH - n)
        assert view.positions[:n].tolist() == positions[:-1]
        assert view.positions[n:].tolist() == (list(range(_WIDTH - n)) if cfg.varlen else [-1] * (_WIDTH - n))
        assert unit.global_loss_tokens == sum(v != -100 for v in labels[1:])
        with torch.device("meta"):
            decoder = spec.build()
        assert isinstance(decoder, Llama3Model) and decoder.lm_head.weight is decoder.tok_embeddings.weight
        context = SimpleNamespace(cp_enabled=False, spmd_dense_mesh=lambda: mtp_mesh)
        with torch.compiler.set_stance("force_eager"):
            x, y, kw, loss = decoder.preprocess_inputs(
                view.to_input_dict("cpu"), parallelism_context=context, parallelism=ParallelismConfig()
            )
        assert x.equal(raw.input) and y.equal(raw.labels) and loss["loss_weights"].equal(y.ne(-100).float())
        attention = kw["attention_metadata"]
        if cfg.varlen:
            meta = attention[VarlenInnerAttention]
            assert meta.cu_seq_q.tolist() == meta.cu_seq_k.tolist() == [0, split, n, _WIDTH]
            assert meta.max_q == meta.max_k == max(split, n - split, _WIDTH - n)
        else:
            index = torch.arange(n)
            visible = attention[FlexInnerAttention].mask_mod(torch.tensor(0), torch.tensor(0), index[:, None], index)
            assert visible.equal(
                torch.block_diag(torch.ones(split, split), torch.ones(n - split, n - split)).bool().tril()
            )
        loader.commit(unit.step)
        assert loader.prepare_step() is None


def test_llama_grain_full_restores_adamw_for_the_same_message_update(tmp_path, mtp_mesh):
    # The shared CPU checkpoint fixture uses a tiny token classifier, retaining
    # real Grain inputs and masks. Actual Llama model preprocessing is tested above.
    from tests.test_grain_unified_mix_monitoring import _advance, _start

    stream, _ = _messages(tmp_path, copies=12)
    model = _model()
    train = recipe(
        seq_len=_WIDTH,
        global_batch_size=2,
        steps=3,
        grain_budget_policy="cumulative",
        shuffle=False,
        optimizer={"implementation": "for-loop"},
    )
    cfg, _ = grain.loaders([stream], train, model, build_model_spec(model, train), _ROOT)
    with ExitStack() as stack:
        uninterrupted = _start(stack, tmp_path, cfg, 1)
        _advance(uninterrupted)
        assert uninterrupted.transaction.save(1)
        restored = _start(stack, tmp_path, cfg, 2)
        assert restored.dataloader.state_dict() == uninterrupted.dataloader.state_dict()
        assert (
            restored.engine.optim.lr_schedulers.get_metrics() == uninterrupted.engine.optim.lr_schedulers.get_metrics()
        )
        expected, grad, params = _advance(uninterrupted)
        actual, resumed_grad, resumed_params = _advance(restored)
        assert actual == expected and resumed_grad.equal(grad) and resumed_params.equal(params)
        assert restored.dataloader.state_dict() == uninterrupted.dataloader.state_dict()


def test_llama_grain_mesh_and_asset_guards(tmp_path):
    model = _model()
    train = recipe(seq_len=_WIDTH, steps=2)
    for edit in (dict(lora={"rank": 8}), dict(cp=2), dict(attn_mask_type="causal")):
        with pytest.raises(ValueError, match="Grain Llama3"):
            validate_grain_decoder(model.model_copy(update=edit), train)
    with pytest.raises(ValueError, match="requires a MoE model"):
        model.model_copy(update={"ep": 2})
    text = tmp_path / "text.jsonl"
    text.write_text('{"text":"example"}\n')
    stream = StreamConfig(local=str(text))
    spec = build_model_spec(model, train)
    for edit, message in (
        (dict(family="qwen3"), "family"),
        (dict(tokenizer_name="qwen3"), "tokenizer_name"),
        (dict(resolution_policy=ResolutionPolicy(), pack_strategy="full_sample"), "text-only"),
    ):
        with pytest.raises(ValueError, match=message):
            grain.loaders([stream.model_copy(update=edit)], train, model, spec, _ROOT)
    pp = dict(pp=2, num_pp_microbatches=2)
    tied = _model(**pp)
    with pytest.raises(ValueError, match="tied"):
        grain.loaders([stream], train, tied, build_model_spec(tied, train), _ROOT)
    untied = _model(flavor="8B", **pp)
    for parallel in (_model(tp=2), untied):
        cfg, _ = grain.loaders([stream], train, parallel, build_model_spec(parallel, train), _ROOT)
        assert (cfg.tp, cfg.pp) == (parallel.tp, parallel.pp)
    chat, _ = _messages(tmp_path)
    with pytest.raises(ValueError, match="unweighted text"):
        grain.loaders([chat], train, untied, build_model_spec(untied, train), _ROOT)
