import io
import os
from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError

from titaninfra.rl.environments.renderer import renderer_for_family
from titaninfra.rl.vision import prepare_images

FAMILY = 'inkling2_loop'


@pytest.fixture(scope='module')
def tokenizer():
    from transformers import AutoTokenizer

    path = Path(os.getenv('INKLING2_TOKENIZER', Path(__file__).parents[1] / 'fixtures/tokenizers' / FAMILY))
    if not (path / 'chat_template.jinja').exists():
        pytest.skip('set INKLING2_TOKENIZER or download tokenizer fixtures')
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True)


def test_render_and_parse(tokenizer):
    renderer = renderer_for_family(tokenizer, FAMILY)
    messages = [{'role': 'user', 'content': '2+2?'}]
    prompt = renderer.render_prompt(messages)
    assert 'Thinking effort level: 0.9' in tokenizer.decode(prompt)
    assert list(prompt) == tokenizer.apply_chat_template(messages, return_dict=True)['input_ids']
    assert renderer.stop_token_ids == (200006,)
    ids = tokenizer.encode('<|message_model|><|content_thinking|>sum<|end_message|>'
                           '<|message_model|><|content_text|>4<|end_message|>', add_special_tokens=False)
    assert renderer.parse_completion(ids, 'length').stop_token_id is None
    answer = renderer.parse_completion([*ids, 200006], 'stop')
    assert answer.content == '4' and answer.stop_token_id == 200006
    assert answer.message.blocks[0].text == 'sum'


def image_messages(size):
    data = io.BytesIO()
    Image.new('RGB', size).save(data, 'PNG')
    return [{'role': 'user', 'blocks': [{'type': 'image', 'source': {'type': 'bytes', 'data': data.getvalue()}}]}]


def test_grid(tokenizer):
    prompt = renderer_for_family(tokenizer, FAMILY).render(image_messages((41, 81)))
    assert prompt.multimodal[0].grid_thw == (1, 3, 2)
    assert prompt.token_ids.count(200054) == 6
    assert prepare_images(image_messages((224, 224)))[0].length == 64


@pytest.mark.parametrize("key,value", [("tp", 2), ("pp", 2), ("cp", 2)])
def test_parallelism(key, value):
    from examples.rl.inkling2_mini_grpo import build_config
    from titaninfra.config import RLConfig

    data = build_config().model_dump()
    data['model'][key] = value
    with pytest.raises(ValueError, match='inkling2_loop'):
        RLConfig(**data)


@pytest.mark.parametrize("gpus,ep", [(4, 4), (8, 4), (8, 8)])
def test_mini_deepep_switch_keeps_ordered_r3_and_sampler(gpus, ep):
    from examples.rl.inkling2_mini_grpo import build_config
    from titaninfra.config import RLConfig
    from titaninfra.rl.expert_replay.visits import layer_visit_schedule

    original = build_config(gpus=gpus, ep=ep)
    assert original.model.ep_backend == "standard"
    payload = original.model_dump()
    payload["model"]["ep_backend"] = "deepep"
    direct = RLConfig(**payload)
    edited = original.model_copy(update={"model": {"ep_backend": "deepep"}})
    assert RLConfig.model_validate_json(edited.model_dump_json()) == direct == edited
    assert edited.model.ep_backend == "deepep" and original.model.ep_backend == "standard"
    assert edited.generator == original.generator and edited.rollout == original.rollout
    assert (edited.model.dp_replicate, edited.model.dp_shard, edited.model.ep) == (gpus // ep, ep, ep)
    replay = edited.algorithm.expert_replay
    assert replay.enabled and edited.generator.enable_prefix_caching and edited.generator.inkling2_r3_cache_isolation
    assert (replay.num_hidden_layers, replay.num_route_layers, replay.top_k, replay.num_experts) == (24, 48, 8, 128)
    assert (replay.loop_start, replay.loop_end, replay.loop_passes) == (6, 18, 3)
    visits = layer_visit_schedule(
        replay.num_hidden_layers, loop_start=replay.loop_start, loop_end=replay.loop_end, loop_passes=replay.loop_passes
    )
    expected = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
    assert [(v.slot, v.layer_index) for v in visits] == list(enumerate(expected))


def test_mini_deepep_auto_shard_tracks_the_trainer_allocation():
    from examples.rl.inkling2_mini_grpo import build_config

    config = build_config(gpus=4).model_copy(update={"model": {"ep_backend": "deepep", "ep": 2, "dp_shard": -1}})
    assert config.model.ep == 2 and config.model.dp_shard == -1
    with pytest.raises(ValidationError, match=r"trainer_gpus=4 resolves model\.dp_shard=4.*model\.ep=8 must divide"):
        config.model_copy(update={"model": {"ep": 8}})
    with pytest.raises(ValidationError, match=r"trainer_gpus=4 cannot realize .*model\.dp_shard=8"):
        config.model_copy(update={"model": {"dp_shard": 8}})
    with pytest.raises(ValidationError, match=r"ep_backend='deepep' requires model\.ep>1"):
        config.model_copy(update={"model": {"ep": 1}})


@pytest.mark.parametrize(
    ("trainers", "generators", "replicas", "ep", "shard", "shared"),
    [
        (8, 8, 1, 8, 8, True),
        (8, 8, 2, 4, 4, True),
        (4, 8, 1, 4, 4, True),
        (4, 4, 1, 4, 4, False),
        (2, 6, 1, 2, 2, False),
    ],
)
def test_mini_automatic_shard_uses_only_training_ranks(trainers, generators, replicas, ep, shard, shared):
    from examples.rl.inkling2_mini_grpo import build_config
    from titaninfra.config import DisjointGPUConfig, RLConfig, ScheduleMode
    from titaninfra.config._pipeline import resolve_dp_degree

    base = build_config(gpus=8)
    if shared:
        placement = base.resources.model_copy(update={"trainer_gpus": trainers})
    else:
        placement = DisjointGPUConfig(
            trainer_gpus=trainers,
            generator_gpus=generators,
            device_ids=base.resources.device_ids,
            sleep_preserve_parameter_names=base.resources.sleep_preserve_parameter_names,
        )
    updated = base.model_copy(
        update={"model": {"dp_replicate": replicas, "dp_shard": -1, "ep": ep}, "resources": placement}
    )
    recipe = RLConfig.model_validate_json(updated.model_dump_json())
    assert recipe.resources.allocated_gpu_count == 8
    assert recipe.resources.trainer_gpus == trainers and recipe.resources.generator_gpus == generators
    assert recipe.model.dp_shard == -1 and recipe.model.ep == ep
    dp = resolve_dp_degree(recipe.model, recipe.resources.trainer_gpus)
    assert dp == trainers and dp // recipe.model.dp_replicate == shard
    assert recipe.physical_schedule is (ScheduleMode.COLOCATED_SLEEP if shared else ScheduleMode.STATIC_DISJOINT)
    for i in range(generators):
        generator = recipe.generator_for_replica(i)
        assert generator.enable_sleep_mode is shared
        assert generator.gpu_memory_utilization == (0.45 if shared and i < trainers else 0.85)
    if replicas == 2:
        with pytest.raises(ValidationError, match=r"model\.ep=8 must divide"):
            recipe.model_copy(update={"model": {"ep": 8}})
    if trainers == 4:
        with pytest.raises(ValidationError, match=r"trainer_gpus=4 cannot realize .*model\.dp_shard=8"):
            recipe.model_copy(update={"model": {"dp_shard": 8}})


def test_mini_placement_checks_precede_schedule_eligibility():
    from examples.rl.inkling2_mini_grpo import build_config
    from titaninfra.config import AsyncConfig, DisjointGPUConfig, PipelinedConfig

    shared = build_config(gpus=4)
    disjoint = shared.model_copy(update={"resources": DisjointGPUConfig(trainer_gpus=4, generator_gpus=4)})
    for recipe in (shared, disjoint):
        with pytest.raises(ValidationError, match="inkling2_loop requires synchronous GRPO with NCCL"):
            recipe.model_copy(update={"schedule": PipelinedConfig(max_policy_age=0, overlap="dcp_save")})
    for schedule in (PipelinedConfig(max_policy_age=1, overlap="train"), AsyncConfig()):
        with pytest.raises(ValidationError, match="disjoint|DisjointGPUConfig"):
            shared.model_copy(update={"schedule": schedule})
        with pytest.raises(ValidationError, match="inkling2_loop requires synchronous GRPO with NCCL"):
            disjoint.model_copy(update={"schedule": schedule})


@pytest.mark.parametrize("replay,backend", [(False, "standard"), (True, "standard"), (True, "deepep")])
def test_mini_expert_count_independent_of_replay(replay, backend):
    from examples.rl.inkling2_mini_grpo import build_config
    from titaninfra.config import RLConfig

    # Six ranks cover three EP pairs, but six-way EP cannot divide the Mini experts.
    six = build_config(gpus=8, expert_replay=replay).model_copy(
        update={"model": {"ep_backend": backend, "dp_shard": -1, "ep": 2}, "resources": {"trainer_gpus": 6}}
    )
    assert six.resources.trainer_gpus == 6 and six.model.ep == 2
    assert six.algorithm.expert_replay.enabled is replay
    with pytest.raises(ValidationError, match=r"model\.ep=6.*128 experts"):
        six.model_copy(update={"model": {"ep": 6}})
    payload = six.model_dump()
    payload["model"]["ep"] = 6
    with pytest.raises(ValidationError, match=r"model\.ep=6.*128 experts"):
        RLConfig.model_validate(payload)


def test_mini_deepep_rejects_disabling_r3_from_either_side():
    from examples.rl.inkling2_mini_grpo import build_config
    from titaninfra.config import RLConfig

    control = build_config(expert_replay=False)
    assert control.model.ep_backend == "standard" and not control.algorithm.expert_replay.enabled
    data = control.model_dump()
    data["model"]["ep_backend"] = "deepep"
    message = "deepep.*algorithm.expert_replay.enabled=True.*ordered.*standard"
    with pytest.raises(ValidationError, match=message):
        RLConfig.model_validate(data)
    with pytest.raises(ValidationError, match=message):
        control.model_copy(update={"model": {"ep_backend": "deepep"}})
    active = build_config().model_copy(update={"model": {"ep_backend": "deepep"}})
    saved = active.model_dump_json()
    with pytest.raises(ValidationError, match=message):
        active.model_copy(update={"algorithm": {"expert_replay": {"enabled": False}}})
    with pytest.raises(ValidationError, match="hybridep"):
        active.model_copy(update={"model": {"ep_backend": "hybridep"}})
    assert active.model_dump_json() == saved


@pytest.mark.parametrize("backend", ["standard", "deepep"])
def test_mini_replay_checks_each_loop_and_router_width(backend):
    from examples.rl.inkling2_mini_grpo import build_config

    config = build_config().model_copy(update={"model": {"ep_backend": backend, "moe_top_k": 8}})
    with pytest.raises(ValidationError, match="expert_replay loop bounds"):
        config.model_copy(update={"algorithm": {"expert_replay": {"loop_passes": 2}}})
    with pytest.raises(ValidationError, match="model.moe_top_k=4.*expert_replay.top_k"):
        config.model_copy(update={"model": {"moe_top_k": 4}})
    assert config.algorithm.expert_replay.num_route_layers == 48 and config.model.moe_top_k == 8


def test_partial_replay_json_does_not_pin_kimi_topology(tmp_path):
    from examples.rl.inkling2_mini_grpo import build_config
    from titaninfra.config import ExpertReplayConfig, RLConfig

    data = build_config(tmp_path).model_dump()
    data["algorithm"]["expert_replay"] = ExpertReplayConfig(record_artifacts=True).model_dump(mode="json")
    spec = RLConfig.model_validate(data).algorithm.expert_replay
    assert spec.enabled and spec.record_artifacts
    assert (spec.num_route_layers, spec.top_k, spec.num_experts) == (48, 8, 128)


def test_backend_gate(monkeypatch, tmp_path):
    from examples.rl.inkling2_mini_grpo import build_config
    from titaninfra.config import RLConfig
    from titaninfra.rl.runtime.monarch import _default_generator_server_spec

    config = build_config()
    monkeypatch.delenv('TITANINFRA_INKLING2_RAW', raising=False)
    with pytest.raises(ValueError, match='TITANINFRA_INKLING2_RAW'):
        _default_generator_server_spec(config, 'converted')
    (tmp_path / 'hf_quant_config.json').write_text('{}')
    monkeypatch.setenv('TITANINFRA_INKLING2_RAW', str(tmp_path))
    monkeypatch.setenv('TITANINFRA_INKLING2_VLLM', 'isolated-vllm')
    command, _, env = _default_generator_server_spec(config, 'converted')
    assert command[:3] == ('isolated-vllm', 'serve', str(tmp_path))
    assert config.resources.shared_gpu_memory_utilization == 0.45
    assert command[command.index("--gpu-memory-utilization") + 1] == "0.45"
    assert config.resources.sleep_preserve_parameter_names == ["visual.*"]
    assert config.generator_for_replica().sleep_preserve_parameter_names == ["visual.*"]
    assert command[command.index("--sleep-preserve-parameter-names") + 1] == "visual.*"
    assert dict(env)['VLLM_PLUGINS'] == 'inkling2_rl'
    assert dict(env)['TITANINFRA_INKLING2_RL'] == '1'
    assert 'PYTHONPATH' in dict(env)
    data = config.model_dump()
    data['generator']['image_inputs'] = True
    with pytest.raises(ValueError, match='image_inputs'):
        RLConfig(**data)


def test_plugin_entry_point_shim(monkeypatch, tmp_path):
    import importlib.metadata as md
    import tempfile

    from examples.rl.inkling2_mini_grpo import build_config
    from titaninfra.rl.runtime.monarch import _default_generator_server_spec

    (tmp_path / 'hf_quant_config.json').write_text('{}')
    monkeypatch.setenv('TITANINFRA_INKLING2_RAW', str(tmp_path))
    monkeypatch.delenv('TITANINFRA_INKLING2_VLLM', raising=False)
    tmp_root = tmp_path / 'tmp'
    tmp_root.mkdir()
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_root))
    monkeypatch.setenv('PYTHONPATH', '/tmp/fake_deps_entry')
    _, _, env = _default_generator_server_spec(build_config(), 'converted')
    env_dict = dict(env)
    assert env_dict['VLLM_PLUGINS'] == 'inkling2_rl'
    assert env_dict['TITANINFRA_INKLING2_RL'] == '1'
    pp = env_dict['PYTHONPATH'].split(os.pathsep)
    assert '/tmp/fake_deps_entry' in pp
    shim_root = pp[0]
    assert Path(shim_root).name.startswith('titaninfra_vllm_plugin_shim_')
    monkeypatch.syspath_prepend(shim_root)
    eps = [ep for ep in md.entry_points(group='vllm.general_plugins') if ep.name == 'inkling2_rl']
    assert len(eps) == 1
    assert eps[0].value == 'titaninfra.rl.backends.vllm.inkling2_rl:plugin'
    from titaninfra.rl.backends.vllm.inkling2_rl import plugin
    assert eps[0].load() is plugin


def test_weight_prefixes():
    from titaninfra.rl.services.trainer import _export_prefixes

    train, frozen = _export_prefixes(FAMILY)
    assert 'model.vision_tower.merger.weight'.startswith(frozen)
    assert not 'model.vision_tower.merger.weight'.startswith(train)
    assert 'model.language_model.layers.6.mlp.experts.down_proj'.startswith(train)
    assert 'lm_head.weight'.startswith(train)


def test_cumulative_wire(tokenizer):
    from titaninfra.rl.vision import image_payload, placeholder_ranges, server_ranges

    renderer = renderer_for_family(tokenizer, FAMILY)
    messages = image_messages((41, 81)) + [{'role': 'assistant', 'content': 'ok'}] + image_messages((40, 40))
    prompt = renderer.render(messages)
    images = prompt.multimodal
    ids = list(prompt.token_ids)
    ranges = placeholder_ranges(ids, images)
    assert [length for _, length in ranges] == [6, 1]
    wire = image_payload(ids, images)['token_ids']
    assert wire.count(200005) == 2 and 200054 not in wire
    for i, span in enumerate(server_ranges(ids, images)):
        offset, length = ranges[i]
        assert span == {'offset': offset - 1, 'length': length + 1, 'is_embed': [False] + [True] * length}
        assert ids[offset - 1] == 200005
    ids[ranges[0][0] - 1] = 42
    with pytest.raises(ValueError, match='marker'):
        image_payload(ids, images)


def test_native_indices():
    import json

    from titaninfra.rl.weights.inkling import serving_names

    if 'INKLING2_RAW' not in os.environ:
        pytest.skip('set INKLING2_RAW and INKLING2_TOKENIZER for release index validation')

    def keys(env):
        return json.loads((Path(os.environ[env]) / 'model.safetensors.index.json').read_bytes())['weight_map']

    names = [name for key in keys('INKLING2_TOKENIZER') if not key.startswith('model.vision_tower.')
             for name in serving_names(key)]
    expected = {k for k in keys('INKLING2_RAW') if k.startswith('model.llm.')
                and not k.endswith(('_weight_scale', '_weight_amax', '_outer_scale_denominator'))}
    assert len(names) == len(set(names)) == 694
    assert set(names) == expected


def test_native_stream():
    import torch

    from titaninfra.rl.weights.inkling import serving_names, serving_tensors

    prefix = 'model.language_model.'
    assert serving_names(prefix + 'norm.weight') == ('model.llm.norm.weight',)
    assert serving_names(prefix + 'layers.6.attention_input.query') == ('model.llm.attn_res.attn_queries.5',)
    assert serving_names('lm_head.weight') == ('model.llm.unembed.weight',)
    x = torch.arange(16).reshape(2, 4, 2)
    parts = serving_tensors({prefix + 'message_input.query': x})
    assert parts['model.llm.middle_cycle_cross_pass_queries'].flatten().tolist() == [0, 1, 6, 7, 8, 9, 14, 15]
    assert parts['model.llm.middle_cycle_cross_pass_kv_queries'].flatten().tolist() == [2, 3, 4, 5, 10, 11, 12, 13]
    with pytest.raises(ValueError):
        serving_names(prefix + 'unknown')


def test_publish_vocab():
    import torch

    from titaninfra.rl.weights.inkling import serving_tensors

    head = torch.arange(200058).reshape(-1, 1)
    embedding = torch.arange(201024).reshape(-1, 1)
    result = serving_tensors({'lm_head.weight': head, 'model.language_model.embed_tokens.weight': embedding})
    padded = result['model.llm.unembed.weight']
    assert result['model.llm.embed.weight'] is embedding
    assert padded.shape == (201024, 1)
    assert torch.equal(padded[:200058], head)
    assert not padded[200058:].count_nonzero()
    with pytest.raises(ValueError, match='rows'):
        serving_tensors({'lm_head.weight': embedding[:200059]})


def test_release_vocab():
    import json

    import torch
    from safetensors import safe_open

    from titaninfra.rl.weights.inkling import serving_tensors

    if 'INKLING2_RAW' not in os.environ:
        pytest.skip('set INKLING2_RAW and INKLING2_TOKENIZER for release validation')

    def read(env, key):
        path = Path(os.environ[env])
        index = json.loads((path / 'model.safetensors.index.json').read_bytes())['weight_map']
        with safe_open(path / index[key], framework='pt', device='cpu') as shard:
            return shard.get_tensor(key)

    for key, rows in [('lm_head.weight', 200058), ('model.language_model.embed_tokens.weight', 201024)]:
        source = read('INKLING2_TOKENIZER', key)
        assert source.shape == (rows, 2304)
        (name, tensor), = serving_tensors({key: source}).items()
        native = read('INKLING2_RAW', name)
        assert native.shape == tensor.shape == (201024, 2304)
        assert torch.equal(native[:rows].view(torch.uint8), tensor[:rows].view(torch.uint8))
        assert not tensor[rows:].count_nonzero()


@pytest.mark.parametrize(
    ("settings", "window", "response"),
    [({}, 32768, 16384), ({"context_tokens": 8192, "max_response_tokens": 4096}, 8192, 4096)],
)
def test_openmath_budget(settings, window, response):
    from examples.rl.inkling2_mini_grpo import build_config

    cfg = build_config(**settings)
    assert cfg.generator.max_tokens == cfg.rollout.max_response_tokens == response
    assert cfg.rollout.max_prompt_tokens == 1024
    assert cfg.train.seq_len == cfg.generator.max_model_len == window
    assert cfg.renderer.reasoning_effort == cfg.rollout.effort == 0.0
    assert cfg.generator.temperature == cfg.rollout.temperature == 0.5


@pytest.mark.parametrize("effort,expected", [(None, "0"), ("none", "0"), ("medium", "0.7"), (0.3, "0.3")])
def test_rollout_effort_in_rendered_tokens(tokenizer, effort, expected):
    from examples.rl.inkling2_mini_grpo import build_config
    from titaninfra.rl.environments.renderer import FamilyMessageRenderer

    cfg = build_config(reasoning_effort=effort)
    renderer = FamilyMessageRenderer(tokenizer, **cfg.renderer.model_dump())
    prompt = tokenizer.decode(renderer.render_prompt([{"role": "user", "content": "6 * 7?"}]))
    assert prompt.count("Thinking effort level:") == 1
    assert f"Thinking effort level: {expected}<" in prompt


def test_brief_math(tokenizer):
    from examples.rl.inkling2_mini_grpo import build_config
    from titaninfra.rl.environments.renderer import FamilyMessageRenderer
    from titaninfra.rl.rubrics.math import extract_boxed_or_last_number

    cfg = build_config()
    renderer = FamilyMessageRenderer(tokenizer, **cfg.renderer.model_dump())
    from titaninfra.rl.datasets.openmath import MATH_SYSTEM_PROMPT

    prompt = tokenizer.decode(renderer.render_prompt([{'role': 'system', 'content': MATH_SYSTEM_PROMPT},
                                                       {'role': 'user', 'content': '6 * 7?'}]))
    assert 'Thinking effort level: 0<' in prompt and r'\boxed{' in prompt
    assert cfg.environment.dataset_mode == 'stream'
    assert extract_boxed_or_last_number(r'\boxed{42}') == extract_boxed_or_last_number('#### 42') == '42'


def test_w13_serving_layout():
    import torch

    from titaninfra.rl.weights.inkling import serving_tensors

    key = 'model.language_model.layers.0.mlp.experts.gate_up_proj'
    hf = torch.arange(48).reshape(2, 6, 4)
    native = serving_tensors({key: hf})['model.llm.layers.0.mlp.experts.w13_weight']
    assert native.is_contiguous()
    assert torch.equal(native[:, ::2], hf[:, :3])
    assert torch.equal(native[:, 1::2], hf[:, 3:])


@pytest.mark.parametrize("saturated", [False, True])
def test_mini_explicit_non_replay_comparison(saturated):
    from examples.rl.inkling2_mini_grpo import build_config
    from titaninfra.config import RLConfig

    config = build_config(saturated=saturated, expert_replay=False)
    restored = RLConfig.model_validate_json(config.model_dump_json())
    assert not restored.algorithm.expert_replay.enabled
    assert not restored.generator.enable_prefix_caching
    assert not restored.generator.inkling2_r3_cache_isolation
