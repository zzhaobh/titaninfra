"""Earlier records must not contribute to a later record's logits or loss gradients."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torchtitan.config.parallelism import ParallelismConfig

from tests.conftest import make_test_model_config
from tests.data.test_split_decode import _vision_tokenizer
from tests.grain_train_support import recipe
from tests.mtp_flex import cpu_flex_reference as cpu_flex_reference
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.test_grain_record_loader import _reader, _text
from tests.test_grain_record_workers import _config, _png
from titaninfra.config import DSparkConfig
from titaninfra.data.grain_layout import compact_record_groups
from titaninfra.engine.grain import Processor, model_batch
from titaninfra.models import load_model_spec
from titaninfra.models._packed_attention import short_conv_offsets
from titaninfra.planning.inputs import resolve_grain_isolation


def _image_records(tmp_path):
    """Four actual Mini Base messages with shifted lengths 35, 33, 25 and 23."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "base.parquet"
    cfg = replace(_config(path, "choose", _png), num_workers=0, global_batch_size=4, moe=True, num_mtp_layers=1)
    source = pq.read_table(path)
    records = source.to_pylist()
    for row, count in zip(records, (12, 10, 2, 0), strict=True):
        row["messages"][1]["blocks"][0]["text"] += (" " + row["id"]) * count
    pq.write_table(pa.Table.from_pylist(records, schema=source.schema), path)
    return cfg


def _views(cfg, width, spec, family, backend, *, variable, draft=None):
    model = make_test_model_config(name=f"{family}/debugmodel", attn_backend=backend, attn_mask_type="block_causal")
    count = cfg.global_batch_size
    train = recipe(
        seq_len=width, local_batch_size=2, global_batch_size=count, grain_budget_policy="cumulative",
        shuffle=False, speculative=draft,
    )
    isolation, reason = resolve_grain_isolation(model, train, spec=spec)
    assert isolation == backend, reason
    # The shortest document moves to the first wave alongside the longest.
    # Read it first in isolation, including its own image grid.
    with _reader(cfg, local=1, size=width) as loader:
        update = loader.prepare_step()
        assert update.gas == count
        it = iter(loader)
        for _ in range(count - 1):
            next(it)
        single = model_batch(next(it), loader)
    with _reader(cfg, local=2, size=width) as loader:
        update = loader.prepare_step(record_isolation=isolation)
        assert update.gas == count // 2 and loader.record_placement[0][0] == (0, count - 1)
        it = iter(loader)
        groups = [[next(it)] for _ in range(update.gas)]
        packed = compact_record_groups(
            groups, loader=loader, update=update, isolation=isolation, variable_length=variable,
        )[0][0]
        assert packed is not groups[0][0]
        assert packed.input.numel() == (int((~groups[0][0].padding_mask).sum()) if variable else width)
        packed = model_batch(packed, loader, compact=True)
    split = int((packed.positions.eq(0) & ~packed.padding_mask).nonzero()[1])
    tail = slice(split, int((~packed.padding_mask).sum()))
    for key in ("input", "positions", "labels"):
        assert torch.equal(getattr(single, key)[~single.padding_mask], getattr(packed, key)[tail])
    return single, packed, tail


def _inputs(model, batch, mesh):
    context = SimpleNamespace(cp_enabled=False, spmd_dense_mesh=lambda: mesh)
    x, y, kw, _ = model.preprocess_inputs(
        batch.to_input_dict("cpu"), parallelism_context=context, parallelism=ParallelismConfig()
    )
    return x, y, kw


@pytest.mark.parametrize("variable", [False, True])
def test_mini_image_short_convs_and_loop_isolate_the_later_answer(tmp_path, mtp_mesh, request, variable):
    cfg = _image_records(tmp_path)
    # Keep the real Base vocabulary and image IDs with the small native decoder and tower.
    spec = load_model_spec("inkling2_loop", "debugmodel")
    spec.image_token_id = 200054
    spec.vocab_size = spec.tok_embeddings.num_embeddings = spec.lm_head.out_features = cfg.label_vocab_size
    draft = DSparkConfig(raw_model_path=str(tmp_path), anchors_per_document=2, anchors_per_microbatch=4)
    single, packed, tail = _views(cfg, 64, spec, "inkling2_loop", "flex", variable=variable, draft=draft)
    assert packed.labels.eq(199999).nonzero().flatten().tolist() == [tail.start - 1, tail.stop - 1]
    offsets = short_conv_offsets(packed.positions, packed.padding_mask, 64)
    assert offsets[:3].tolist() == [0, tail.start, tail.stop] and offsets[3:].eq(packed.input.numel()).all()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(231)
        model = spec.build()
        model.init_states()

    with torch.compiler.set_stance("force_eager"):
        solo = _inputs(model, single, mtp_mesh)
        pair = _inputs(model, packed, mtp_mesh)
        x, labels, kw = pair
        patches, other = kw["grid_thw"].prod(-1).tolist()
        pixels = kw["pixel_values"]
        assert patches == other > 0 and torch.equal(pixels[patches:], solo[2]["pixel_values"])
        # Perturb only the first image and its last answer token, close to the conv reset.
        changed = pixels.clone()
        changed[:patches] = changed[:patches].roll(1, dims=-1)
        tokens = x.clone()
        tokens[tail.start - 2] += 1
        altered = tokens, labels, dict(kw, pixel_values=changed)
        assert not torch.equal(pixels[:patches], changed[:patches])
        with torch.no_grad():
            expected = model(solo[0], **solo[2])[~single.padding_mask]
            before = model(x, **kw)
            after = model(tokens, **altered[2])
            assert not torch.equal(before[: tail.start - 2], after[: tail.start - 2])
            torch.testing.assert_close(before[tail], after[tail], atol=0, rtol=0)
            # Native experts cast to BF16, and a standalone row changes the grouped GEMM layout.
            torch.testing.assert_close(before[tail], expected, rtol=1e-3, atol=1e-3)
            del after

        # PyTorch CPU Flex supports forward only. Differentiate the same native
        # masks and score modifiers using the existing small-grid reference.
        request.getfixturevalue("cpu_flex_reference")

        def gradients(inputs, active, native):
            ids, y, kwargs = inputs
            image = kwargs["pixel_values"].detach().requires_grad_()
            model.zero_grad(set_to_none=True)
            embeddings = []

            def retain_tokens(_module, _args, output):
                output.retain_grad()
                embeddings.append(output)

            with model.embed_norm.register_forward_hook(retain_tokens):
                logits = model(ids, **dict(kwargs, pixel_values=image))[active]
            torch.testing.assert_close(logits.detach(), native, rtol=1e-3, atol=1e-3)
            F.cross_entropy(logits, y[active]).backward()
            (embedded,) = embeddings
            inactive = torch.ones_like(y, dtype=torch.bool)
            inactive[active] = False
            assert embedded.grad[inactive].count_nonzero() == 0
            assert embedded.grad[active].count_nonzero() > 0
            assert image.grad[-other:].count_nonzero() > 0
            assert image.grad[:-other].count_nonzero() == 0
            grads = {name: p.grad for name, p in model.named_parameters()}
            for name in ("layers.0.attention_conv", "layers.0.ffn_conv", "layers.0.attention.k_conv_weight"):
                assert grads[name].count_nonzero() > 0
            grads["pixels"] = image.grad[-other:]
            grads["tokens"] = embedded.grad[active]
            return grads

        paired = gradients(pair, tail, before[tail])
        perturbed = gradients(altered, tail, before[tail])
        torch.testing.assert_close(perturbed, paired, rtol=0, atol=0)
        del perturbed
        independent = gradients(solo, ~single.padding_mask, expected)
        for name, grad in independent.items():
            assert (grad - paired[name]).norm() <= 0.01 * grad.norm(), name


@pytest.mark.parametrize("variable", [False, True])
def test_qwen3_varlen_offsets_isolate_logits_and_gradients_on_cpu(tmp_path, mtp_mesh, monkeypatch, variable):
    """Keep the decoder, RoPE, Varlen dispatch and offsets. Only the CUDA kernel uses a CPU oracle."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torchtitan.models.common.attention import attention

    def segments(q, k, v, cu_q, cu_k, max_q, max_k, *, scale, window_size, enable_gqa, **kwargs):
        assert torch.equal(cu_q, cu_k) and max_q == max_k and window_size == (-1, 0)
        lengths = cu_q.diff().tolist()
        assert sum(lengths) == q.size(0) and max(lengths) <= max_q
        outputs = []
        with sdpa_kernel(SDPBackend.MATH):
            for pieces in zip(*(t.split(lengths) for t in (q, k, v)), strict=True):
                if pieces[0].size(0):
                    out = F.scaled_dot_product_attention(
                        *(t.transpose(0, 1).float() for t in pieces), scale=scale, is_causal=True, enable_gqa=enable_gqa
                    )
                    outputs.append(out.transpose(0, 1))
        return torch.cat(outputs).to(v.dtype)

    monkeypatch.setattr(attention, "varlen_attn", segments)
    spec = load_model_spec("qwen3", "debugmodel", attn_backend="varlen", seq_len=128)
    spec.layers = spec.layers[:1]
    vocab = tmp_path / "vocab"
    tokenizer = _vision_tokenizer()
    tokenizer.add_tokens(["x", "yes"])
    tokenizer.save_pretrained(vocab)
    cfg, _ = _text(tmp_path, choose=2)
    cfg = replace(
        cfg, global_batch_size=2, varlen=True, processors=[Processor(str(vocab), True)],
        asset_files=[(str(vocab / "tokenizer.json"),)], label_vocab_size=spec.vocab_size,
    )
    single, packed, tail = _views(cfg, 128, spec, "qwen3", "varlen", variable=variable)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(317)
        model = spec.build()
        model.init_states(buffer_device=torch.device("cpu"))

    with torch.compiler.set_stance("force_eager"):
        solo = _inputs(model, single, mtp_mesh)
        pair = _inputs(model, packed, mtp_mesh)
        x, y, kw = pair
        metadata = kw["attention_metadata"][attention.VarlenInnerAttention]
        expected = [0, tail.start, tail.stop] + ([] if variable else [128])
        assert metadata.cu_seq_q[: len(expected)].tolist() == expected
        changed = x.clone()
        changed[: tail.start] = (changed[: tail.start] + 1) % spec.vocab_size

        def observe(inputs, active):
            ids, labels, kwargs = inputs
            model.zero_grad(set_to_none=True)
            logits = model(ids, **kwargs)
            F.cross_entropy(logits[active], labels[active]).backward()
            return logits.detach(), {name: p.grad for name, p in model.named_parameters()}

        independent, expected_grad = observe(solo, ~single.padding_mask)
        before, grad = observe(pair, tail)
        after, changed_grad = observe((changed, y, kw), tail)
        assert not torch.equal(before[: tail.start], after[: tail.start])
        torch.testing.assert_close(before[tail], after[tail], rtol=0, atol=0)
        torch.testing.assert_close(grad, changed_grad, rtol=0, atol=0)
        torch.testing.assert_close(before[tail], independent[~single.padding_mask])
        torch.testing.assert_close(grad, expected_grad)
