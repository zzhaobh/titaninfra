# Vector environment integration template

[grpo.py](grpo.py) connects a text-only Kimi-VL policy to a small PyTorch
[position simulator](simulation.py). The template needs no simulator SDK.
Device execution, policy updates, publication and recovery remain unverified.

## Inspect the plan without allocating devices

From the repository root, import the configuration and propose one host.

```python
from recipes.vector_environment.grpo import config
from titaninfra.config import ClusterConfig, preflight

candidate = preflight(rl=config, cluster=ClusterConfig(nodes=1, gpus_per_node=4)).require_valid()
print(candidate.allocation, candidate.pending)
```

The controller requests two trainers, one generator and one environment
worker on separate devices, in that order. Only the trainers form the training
mesh. Four environment slots can admit one four-sibling group at once.
To try two environment workers in the plan, set `environment_gpus=2` and
propose five devices. This changes available slots, leaving the draw size
at one prompt and four siblings.

## Replay a scene on CPU

This exercise needs PyTorch. It does not load policy weights or start a controller.

```python
from recipes.vector_environment.simulation import build, scenes
from titaninfra.rl.environments.vector import ActionBatch, ResetBatch

sample = next(scenes())
env = build(device="cpu", capacity=2)
try:
    initial = env.reset(ResetBatch((0, 1), (sample.sample_id,) * 2, (sample.metadata["scene_seed"],) * 2))
    assert initial.state_digests[0] == initial.state_digests[1]
    result = env.step(ActionBatch((1,), (((-1.0,),),)))
    print(result.observations, result.rewards, result.executed_lengths)
finally:
    env.close()
```

## Connect a simulator

1. Replace `build(device, capacity)` with a synchronous factory on the assigned
   device. Keep device imports and allocations inside the factory or adapter.
   This adapter stores positions on the requested device and never substitutes
   a CPU for an unavailable GPU.
2. Derive the initial state from the sample ID and scene seed. Each sibling
   owns its slot. Request IDs vary the policy sampling seed independently.
   Reset and step only the named slots and preserve their order. The service
   adds the initial observation to the prompt. State digests stay private.
3. Return one transition per action. In `position-v1` the policy emits a JSON
   array such as `[-1]`. Each decision advances one physics step. The simulator
   clips the displacement to [−1, 1] and adds it to x. Each step earns
   `abs(old_x) - abs(new_x) - 1/16`. Reaching `abs(x) <= 0.125` adds one
   point and terminates the episode. A miss on step eight truncates it.
   Both outcomes retain the sum of executed rewards. Invalid JSON, nonfinite
   values and wrong action dimensions end the session without scoring the
   group. Set `action_dim` to the expected width on fixed-width adapters
   (here `1`) to catch dimension errors before dispatch.
4. Before a future controller run, set `hf` to matching Kimi-VL-A3B-Instruct
   weights and tokenizer and set `output` to a fresh writable directory.
   Use the [shared launcher](../../scripts/tools/launch_multinode.sh) in
   single-host controller mode. If an update is missing, inspect action syntax,
   complete sibling groups and reward variation first. A CPU replay does not
   verify CUDA binding or establish that a policy update occurred.
