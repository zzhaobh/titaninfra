# Training recipes

A recipe combines a typed Python configuration, an entry point, a Bash
launcher and a guide to interpreting the run. Run these from a source checkout
after [installation](../README.md#installation). The factories in
[examples](../examples/) own model defaults. These launchers show which
settings to change for a particular experiment.

| Start here | Workload | First check |
| --- | --- | --- |
| [Inkling-2-Mini](inkling2_mini/README.md) · [中文指南](../docs/zh-CN/recipes.md) | Continued pretraining, text and image SFT, single-host math GRPO | `NPROC_PER_NODE=4 bash recipes/inkling2_mini/run.sh sft plan` |

Try an offline layout calculation from the repository root with Python 3.9+
before installing the training stack. Compare the rows with a fixed global
budget and with the default budget that follows the initial worker count.

```bash
R=recipes/inkling2_mini/run.sh
NNODES=2:4 NPROC_PER_NODE=8 bash "$R" pretrain plan --global-batch-size 48
NNODES=2:4 NPROC_PER_NODE=8 bash "$R" pretrain plan
```

Use [the Mini guide](inkling2_mini/README.md#plan-the-mesh-before-reserving-gpus)
to interpret these numbers and move on to real data checks.

## Launch convention

Run the recipe once per pod. Use the [standard Bash launcher](../scripts/tools/launch_multinode.sh)
for torchrun, the PyTorch allocator, node-local caches, networking and recovery.
Read the [Kubernetes setup](inkling2_mini/README.md#kubernetes-and-local-launch)
before selecting the mesh. Keep launchable recipes here at the project root.

## How to read and extend a recipe

1. **Inspect** the config and its upstream factory. Keep site paths in the
   environment and put the optimizer, data budget and mesh in reviewable code.
2. **Check** real data without provisioning GPUs. State exactly what the
   check covers. Capture the resolved settings and checkpoint location.
3. **Train** a short run in a fresh directory. Verify a real optimizer update
   and compare the next update after a full-state restart.
4. **Tune** a single factor on the same inputs. Report valid tokens, elapsed
   time, peak memory and evaluation quality alongside the hardware and revision.

When adding a directory, link it here, provide a copyable small run and
a scale-up example, document the first failure to inspect, and add a
configuration regression under [tests](../tests/). Keep generated logs,
datasets, secrets and checkpoints outside the checkout. Optional library
features such as ActionRecipe live in [titaninfra/recipes](../titaninfra/recipes/).
