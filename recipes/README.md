# Training recipes

Open a Python file, edit its Pydantic objects and run it with the matching
allocation. Each recipe ends with a direct call to the trainer under a main
guard. You can also import the objects to inspect them on CPU after
[installation](../README.md#installation).

Import configuration types from `titaninfra.config` and trainers from `titaninfra`. Use `OfflineTrainer(model=model, train=train, streams=streams).run()` for offline training and `RLTrainer(config, ...).run()` for GRPO. Your IDE can show the available fields and jump to their definitions.

| Stage | Python entry point | Configuration |
| --- | --- | --- |
| Mini pretraining and CPT | [pretrain.py](inkling2_mini/pretrain.py) | DistMuon on eight GPUs, JSONL text and exact budgets |
| Mini text and image SFT | [sft.py](inkling2_mini/sft.py) | DistMuon on eight GPUs, Parquet conversations, cumulative budgets and frozen vision |
| Mini text GRPO | [grpo.py](inkling2_mini/grpo.py) | DistMuon on eight GPUs, ordered expert replay and colocated vLLM |
| Kimi-VL image SFT | [sft_dist_muon.py](kimi_vl/sft_dist_muon.py) | Four training ranks, standard EP2, frozen MoonViT and one pass over Parquet messages |
| Kimi-VL image GRPO | [kimi_geometry3k_dist_muon.py](../examples/rl/kimi_geometry3k_dist_muon.py) | Four trainers and four generation GPUs, synchronous single-turn updates |
| Vector GRPO template | [grpo.py](vector_environment/grpo.py) | [Position control](vector_environment/README.md), synchronous text actions and dedicated environment devices |

```python
from recipes.inkling2_mini.sft import model, streams, train

print(model.name, streams[0].local, train.optimizer.muon_lr, train.optimizer.lr, train.ckpt_interval)
```

Read [Inkling-2-Mini](inkling2_mini/README.md) or the
[Chinese guide](../docs/zh-CN/recipes.md) for inputs, launch commands and recovery.

## Launch convention

Call the [shared launcher](../scripts/tools/launch_multinode.sh) once per pod.
It starts one Grain worker per GPU. For single-host GRPO, `--controller`
lets Monarch create the worker groups.

```bash
bash scripts/tools/launch_multinode.sh recipes/inkling2_mini/sft.py
bash scripts/tools/launch_multinode.sh --controller recipes/inkling2_mini/grpo.py
```

Read the [Kubernetes setup](inkling2_mini/README.md#kubernetes-and-local-launch)
before selecting the mesh. Keep launchable recipes here at the project root.

## How to read and extend a recipe

1. **Inspect** the typed configuration. Keep each experiment's defaults in one
   Python module. Give paths and schedules named arguments. Derive placement
   at launch and keep the import free of training, data reads and CLI parsing.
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
