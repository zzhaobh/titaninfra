"""Convert Mini HF names to the released NVIDIA loader layout at publication."""

_ROOT = {
    'lm_head.weight': 'unembed.weight',
    'model.language_model.embed_tokens.weight': 'embed.weight',
    'model.language_model.embed_tokens.embed_norm.weight': 'embed_norm.weight',
    'model.language_model.final_input.query': 'attn_res.output_query',
    'model.language_model.norm.weight': 'norm.weight',
}
_LAYER = {
    'input_layernorm.weight': 'attn_norm.weight',
    'post_attention_layernorm.weight': 'mlp_norm.weight',
    'post_attention_convolution.conv1d.weight': 'attn_sconv.weight',
    'post_mlp_convolution.conv1d.weight': 'mlp_sconv.weight',
    'mlp.gate.weight': 'mlp.gate.weight',
    'mlp.gate.e_score_correction_bias': 'mlp.gate.bias',
    'mlp.experts.gate_up_proj': 'mlp.experts.w13_weight',
    'mlp.experts.down_proj': 'mlp.experts.w2_weight',
    'self_attn.q_proj.norm.scale': 'attn.q_l2_clip.scale',
    'self_attn.relative_position_bias.norm.scale': 'attn.rel_l2_clip.scale',
    'self_attn.relative_position_bias.linear.weight': 'attn.wr_du.weight',
    'self_attn.relative_position_bias.proj': 'attn.rel_logits_proj.proj',
    'self_attn.o_proj.gate_proj.weight': 'attn.gate_attn.weight',
    'self_attn.sink_proj.weight': 'attn.attn_sink_proj.weight',
}
for stream, proj in zip('qkvo', ('wq_du', 'wk_dv', 'wv_dv', 'wo_ud'), strict=True):
    _LAYER[f'self_attn.{stream}_proj.linear.weight'] = f'attn.{proj}.weight'
for stream in 'qkv':
    _LAYER[f'{stream}_input_layernorm.weight'] = f'{stream}_input_norm.weight'
for stream in 'kv':
    for src, dst in [('static_weight', 'static_w'), ('weight_proj.weight', 'weight_proj'), ('conv1d.weight', 'weight')]:
        _LAYER[f'self_attn.{stream}_proj.sconv.{src}'] = f'attn.{stream}_sconv.{dst}'
for stream in ('q', 'k', 'v', 'mlp'):
    controller = 'attn' if stream == 'q' else stream
    for src, dst in [('down_proj', 'down'), ('forget_gate_proj', 'forget'), ('message_gate_proj', 'gain')]:
        _LAYER[f'{stream}_message_gate.{src}.weight'] = f'controllers.{controller}.{dst}_weight'


def serving_names(key: str) -> tuple[str, ...]:
    if key.startswith('model.vision_tower.'):
        return (key,)
    if key in _ROOT:
        return ('model.llm.' + _ROOT[key],)
    if key == 'model.language_model.message_input.query':
        return ('model.llm.middle_cycle_cross_pass_queries', 'model.llm.middle_cycle_cross_pass_kv_queries')
    prefix = 'model.language_model.layers.'
    if key.startswith(prefix):
        layer, _, suffix = key[len(prefix):].partition('.')
        if suffix == 'attention_input.query' and int(layer) > 0:
            return (f'model.llm.attn_res.attn_queries.{int(layer) - 1}',)
        if suffix == 'mlp_input.query':
            return (f'model.llm.attn_res.mlp_queries.{layer}',)
        if suffix in _LAYER:
            return (f'model.llm.layers.{layer}.{_LAYER[suffix]}',)
    raise ValueError(f'unknown Inkling serving key: {key}')


def serving_tensors(weights):
    result = {}
    for key, tensor in weights.items():
        names = serving_names(key)
        if key.endswith('.mlp.experts.gate_up_proj'):
            # HF stacks two row blocks; native SwiGLU consumes adjacent (gate, up) pairs.
            tensor = tensor.unflatten(1, (2, -1)).transpose(1, 2).flatten(1, 2).contiguous()
        if key == 'lm_head.weight':
            # ParallelLMHead loads the padded vocabulary; logits stop at the real vocabulary.
            if tensor.ndim != 2 or tensor.shape[0] != 200058:
                raise ValueError(f'Inkling output head requires 200058 rows, got {tensor.shape}')
            from torch.nn.functional import pad

            tensor = pad(tensor, (0, 0, 0, 201024 - 200058))
        if len(names) == 1:
            result[names[0]] = tensor
        else:
            # The HF stream order is attention, key, value, MLP.
            for name, streams in zip(names, ([0, 3], [1, 2]), strict=True):
                result[name] = tensor[:, streams].flatten(0, 1).contiguous()
    return result


class ServingAdapter:
    def __init__(self, adapter):
        self.adapter = adapter

    def to_hf(self, state_dict, *, to_quantized_layout=False):
        return serving_tensors(self.adapter.to_hf(state_dict, to_quantized_layout=to_quantized_layout))
