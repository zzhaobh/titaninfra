# Action post-training

Use this recipe when an assistant predicts an action as text and the model
needs dedicated action tokens. Ordinary message streams can continue to use
their original model directories and masks. Importing `titaninfra.recipes`
does not edit a tokenizer, register an encoder or change a training config.

## Prepare once, attach on workers

```python
from titaninfra.recipes import ActionRecipe

recipe = ActionRecipe(
    family="inkling2_loop",
    reserved_ids={"<|content_action|>": 200007},
)
model = recipe.prepare("/models/mini-float", "/models/mini-action")
```

Start from a converted floating-point HF checkpoint. Review the source
tokenizer before choosing a slot. This example uses a Mini placeholder.
The preparation step writes to a separate directory and verifies the two
tokenizer readers against the original IDs. Omitting `reserved_ids` appends
IDs. The input embedding and output head can have different capacities.
An appended ID gets a row initialized from its original tokenization in
each matrix. A reused slot keeps its existing rows. Image ID 200054 is
reserved by the Mini vision protocol.

```python
# Construct the same recipe on each worker.
model = recipe.attach("/models/mini-action")
center = model.message_center(reasoning_effort="none")
prompt = center.render([{"role": "user", "content": "Move the gripper."}])
```

Pass `model.train_options` to a fresh SFT `TrainConfig` and
`model.stream_options` to `StreamConfig`. Supply the dataset and image
resolution policy separately. For RL, use `str(model.path)` as the HF
checkpoint and `model.rollout_options` in `RolloutConfig`. These option
sets contain separate copies of the same supervision policy.

An assistant may include `{"type":"action","text":"3,4"}` in `blocks`.
Adjacent actions share a single envelope. With the default
`supervise_only=["action"]`, the payload and custom delimiters receive
loss. Native role tags, stops, images and unrelated blocks stay in context.
A forced prefix can have `weight=0` when the boundary is token-aligned.
Token masks never freeze weights or restrict which parameters are trainable.

## Checkpoint and inference

The full DCP stores the tokenizer assets and recipe manifest for resume.
Export the trained weights with
`model.export(checkpoint, output, model_name="inkling2_loop/Mini")`.
The resulting HF directory contains safetensors and the matching Python
encoder. Inspect the exported code before importing it.

```python
# Run from the exported model directory.
from encoding import load_encoder

encoder = load_encoder(reasoning_effort="none")
messages = [{"role": "user", "content": "Move the gripper."}]
ids = encoder.encode_messages(messages)
# After generation, pass only sampled IDs including the actual stop.
# result = encoder.verify_action(messages, new_ids, finish_reason="stop")
```

The adapter is explicit. `encoder.apply_chat_template` delegates to the
native encoder. The recipe removes the original Jinja template from its own
output. Loading the tokenizer does not run the exported encoder. A compatible
model runtime and the Python dependencies listed in `encoding/README.md`
are still required.

## Module boundaries

| File | Responsibility |
| --- | --- |
| [recipe.py](recipe.py) | Public composition API and read-only attachment |
| [protocol.py](protocol.py) | Family markers, weight names and atomic token checks |
| [vocabulary.py](vocabulary.py) | Offline slot selection, tokenizer edits and safetensors rows |
| [assets.py](assets.py) | Checkpoint manifest, matching dimensions and asset validation |
| [segments.py](segments.py) and [parsing.py](parsing.py) | Action framing and offsets in sampled token IDs |
| [validation.py](validation.py) and [replay.py](replay.py) | Compare prompt, images, sampled IDs and SFT targets, then verify recorded RL evidence |
| [portable.py](portable.py) | Bundle and pin the encoder subset for one family |

The shared Message schema owns `ActionBlock`. SFT and RL use the same
block-to-segment mapping in `data/sft/loss_policy.py`. The family encoder
decides where an action is legal. Keep the wire protocol, vocabulary work
and validation in this recipe. A future recipe should be a sibling package
with its own public entry point and version.

## Adding a family

1. Specify delimiters, protected IDs, matrix keys and capacities. Check the
   family config, tokenizer, HF weight mapping and any packed backend.
2. Wire the native family encoder into the segment builder and completion
   parser. Declare supported blocks explicitly. Reject unsupported layouts.
3. Update the portable source set and exercise it in an isolated interpreter.
   Verify the original model still produces identical IDs, labels and stops.
4. Extend [the action tests](../../../tests/sft/test_message_actions.py)
   with real tokenizer fixtures. Cover masked prefixes, truncated responses,
   images where applicable, mismatched manifests, replay, and HF export.
   Compare a real SFT and RL update and resume before declaring runtime support.

Mini's packed vLLM path currently requires unchanged matrix sizes. Use a
reserved slot for RL. Weighted RL cannot be combined with expert replay.
The action replay check covers a single complete Mini turn. Qwen3 supports
a terminal action run without tool calls. Other families reject the recipe.
