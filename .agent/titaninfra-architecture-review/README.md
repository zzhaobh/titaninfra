# TitanInfra architecture review

This repository owns the [import and structural rules](boundaries.toml) and the [validation guide](acceptance.md). Use them when reviewing data loading, models, parallel layouts, training strategies, optimizers, publication, recovery, and tests. The review works with any agent or a human reviewer. There is no project-specific skill to install.

## Run the review

Install the [general Python reviewer](https://github.com/zzhaobh/coding-standards#install) once in a separate checkout. Use its activated environment and exported `REVIEW` path. Run the following commands from the TitanInfra repository root.

```bash
POLICY=".agent/titaninfra-architecture-review/boundaries.toml"
python -B "$REVIEW" --policy "$POLICY" --base HEAD --deep --json
```

Use the merge base with the target branch for a pull request. If the checkout contains older edits, use `--snapshot` before starting, then compare with `--since FILE`. Keep the same policy and directory options on both runs. Keep snapshots and training receipts out of version control. For a checkout with a different test layout, select its acceptance and script directories with `--acceptance-dir` and `--scripts-dir`.

The policy covers production imports of tests, data dependencies on training, model and kernel dependencies on execution policy, reverse checkpoint dependencies, and cross-module private imports. It also checks a concrete resource-layout decision in kernels. The reviewer follows indirect paths through helpers and re-exports. The shortest import path identifies where to investigate. Verify that the value actually affects the decision.

## Trace a real execution path

1. Choose a recipe and the nearest compatible variant. Record the configuration field, resolved value, builder or worker, and observable result. Confirm which files exist in this revision.
2. Separate facts available at configuration time from bindings established at distributed startup and state available only on recovery. If two layers decide the same thing from the same inputs, identify the existing result they can share.
3. Use `--route FROM.py TO.py` on a suspected dependency and `--impact FILE:LINE` on the relevant definition. Compare static callers with observed `--trace` edges if available. Follow one decision through to the tests. If a tool is unavailable, use the checklist below and identify the unverified evidence.

## Locate the owner of each decision

| Area | What it owns | What to investigate |
| --- | --- | --- |
| Grain and data loading | Samples, document boundaries, packing, valid tokens, budgets, cursors, and resume identity | Why does data preparation choose a device, optimizer, or RL algorithm? Can online and offline paths share the same data representation? |
| Model family | Structure, parameter roles, sharding constraints, vocabulary, and weight mapping | Why does a kernel need a schedule, service URL, or GPU count? Would another compatible size require trainer changes? |
| Planning and construction | Compatibility checks and resolved choices | Which facts first become available on a worker or during recovery? Can the existing typed plan carry the result? |
| Engine and optimizers | Bound operations, complete logical matrices, parameter ownership, and update semantics | Does the hot path dispatch by model name on every step? Why would adding an optimizer affect sampling or tokenization? |
| Recovery and weight publication | Committed state, cursors, manifests, and versions | Which component commits the update? Check empty updates, rollback, draft pairing, and reloads on the receiver. |
| Acceptance tests | Inputs, execution, and independent observations | Does the test reproduce the training algorithm or import an executable as a utility? |

Reuse model family definitions, existing operator bindings, plan outputs, and the training lifecycle. Keep family-specific behavior under `titaninfra/models/<family>/`. Before adding an interface, identify two real implementations, the difference the current interface cannot express, and the code the new interface would replace. Avoid per-model proxies, forwarding directories, and duplicate registries.

## Report the result

- Inspect each [policy finding](boundaries.toml) in context. Distinguish a necessary data contract from a dependency on execution policy. Preserve genuinely shared operations.
- Use the Python graph metrics to report production code, the acceptance directory, and the union of scripts, moved code, and affected callers. Explain which duplication each new internal edge removes or which invariant it protects. Check whether complexity migrated into a widely used module. Mark absent directories as inapplicable.
- Use the [validation guide](acceptance.md) to select affected checks. Keep negative cases and record actual results. For a test migration pass the two captures to `--coverage`. For a hot path [prepare two untraced receipts](acceptance.md#compare-training-receipts) before passing them to `--benchmark`. Keep missing evidence explicit. Report static checks, functional behavior, and training efficiency separately.
- Name the files a developer would need to edit to add another compatible model, data source, or training strategy. Explain any remaining changes in unrelated layers.

## Maintenance

Update the policy and its validation examples alongside changes to the owning code. Keep shared analysis algorithms in the general reviewer. A structural rule carries both a valid and an invalid Python example so the reviewer checks its behavior before scanning.

Adapted from [Coding Standards at 3d0f9cf](https://github.com/zzhaobh/coding-standards/tree/3d0f9cf9d4ab358dfc90f8076270b90889b43f01/skills/titaninfra-architecture-review). The original [BSD 3-Clause notice](LICENSE) is included here.
