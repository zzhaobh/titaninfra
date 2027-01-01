# TitanInfra validation guide

Use the target repository's test conventions and acceptance thresholds. Select the rows affected by the change. Keep a record of the revision, inputs, commands, expected outcomes, and observed results.

| Change | Check for preserved behavior | Independent failure case |
| --- | --- | --- |
| Data loading and packing | Fix sample order and compare segments, masks, loss denominator, final batch, and the first batch after resume. | Swap sample order, corrupt a cursor, or supply an inconsistent token count. |
| Models and kernels | Test a second compatible model size. Compare weight names, frozen parameters, forward outputs, and gradients. | Reject an unsupported layout before allocation or at the earliest point where the constraint is known. |
| Optimizers and parallelism | Check parameter coverage, complete logical matrices, shard ownership, the first update, and the first update after resume. | Duplicate a parameter, remove optimizer state, or supply the wrong shard mapping. Check the original failure reason. |
| RL and weight publication | Compare log probabilities for fixed actions under the same policy. Verify versions on the actual receiver and distinguish sampled checks from a full reload. Exercise two consecutive successful updates for full reloads. | Try a stale version, a partial replica update, or inconsistent aggregate counts. |
| Script consolidation | Map every previous scenario to its replacement. Check fixtures, execution order, tolerances, and negative cases. | Replay a previously rejected input and verify that it still fails for the same reason. |

## Measure the complete change

Include the original scripts, new destinations, callers, and tests. Compare the same paths before and after. Report physical lines, entry points, supporting modules, internal edges, incoming and outgoing edges, and distinct reachable pairs. Supporting modules equal the file count minus the entry points. Explain added and removed edges across directories. Apply any project requirement for net reduction to the full union.

Before deleting a private symbol, check aliases, module attributes, dynamic reads, and test doubles. Making a symbol public can leave the same coupling in place. Keep expected values independent of the production function under test.

## Compare coverage on the same source

Run the old and new test suites against one production revision. For each affected module, subtract the new set of covered lines and branch pairs from the old set. Investigate every lost line and branch before comparing totals. Record skips, deselections, expected failures, subtests, and hardware conditions separately. Retain a known invalid input and its expected rejection reason.

## Verify training efficiency

Match the model, input sequence, hardware topology, compilation state, precision, evaluation cadence, and checkpoint cadence. Use comparable steady-state windows and report cold start separately.

| Metric | Calculation |
| --- | --- |
| Useful throughput | Tokens contributing to the loss of committed updates divided by elapsed wall time |
| Cost per effective update | Allocated GPU-seconds in the window divided by the number of effective updates |

Include rejected work, waits, and draining in elapsed time. Report peak memory and keep raw measurements. A window with zero effective updates cannot demonstrate success. Separate traced diagnostic runs from untraced benchmarks. If matching hardware, workloads, or baselines are unavailable, name the remaining uncertainty. Obtain authorization before starting remote work.

## Compare training receipts

Keep the original receipts. Work on local copies, adding the verified `workload` and `peak_allocated_mib` if the native benchmark stores them separately. Keep the workload descriptor identical across runs. Include seeds, ordering, and hardware identity in the input and topology descriptions. Record the implementation change under test outside that descriptor. For example, a fixed-work receipt could contain the following synthetic measurements.

```json
{
  "workload": {
    "model": "example",
    "inputs": "ordered-fixture-A-seed-42",
    "topology": "2 GPUs, DP2",
    "precision": "bf16",
    "compile": false,
    "window": "committed steps 11 through 30",
    "validation": 10,
    "checkpoint": 20
  },
  "seconds": 20,
  "allocated_gpu_seconds": 40,
  "effective_actions": 10000,
  "effective_updates": 20,
  "peak_allocated_mib": 2048,
  "traced": false
}
```

Use the [project converter](benchmark.py) to check each raw measurement and compute comparable metrics. Its output contains only the workload and the three performance metrics. The general reviewer compares the measurements without executing project code. Use the converter only from a trusted checkout.

```bash
converter=".agent/titaninfra-architecture-review/benchmark.py"
python -B -m doctest "$converter"
results="$(mktemp -d)"
python -B "$converter" before.json > "$results/before.json" &&
python -B "$converter" after.json > "$results/after.json" &&
python -B "$REVIEW" --benchmark "$results/before.json" "$results/after.json" --tolerance 1 --json
```

Keep the original receipts and remove temporary files once the review is complete. The converter also accepts `wall_seconds` and `effective_loss_tokens` from a utilization window. Keep the same definition of effective work in both receipts. Use peak allocated memory consistently. A device sampler's total used memory measures something different. The example yields 500 useful tokens/s and two GPU-seconds per effective update. Traced runs, invalid measurements, and mismatched workload descriptors return exit 2. Throughput drops or increases in cost or peak memory above the tolerance return exit 1. The default is one percent. This threshold is a review trigger. Inspect raw values, uncertainty, and task quality before accepting any improvement.

## Example

A kernel needs a particular tensor layout. The training script also requires synchronous scheduling and a single host. Hold the layout fixed while changing the schedule, then vary the layout with the same schedule. Inspect where each failure occurs. Keep layout constraints with the kernel and resource checks with the existing execution plan. Relax a restriction only after testing another path or establishing exactly where it is incompatible.
