# Experiment ledger

The configuration loader reads configs/default.yaml, then any parent experiment and the selected overrides. Each job fits one shape. Candidate points, query splits, labels, sampled supervision indices and Eikonal queries are shared by seed. Adam uses cosine decay and learning rate 0.001. The objective is mean absolute distance error plus 0.1 times mean squared deviation of spatial gradient norm from one. Two zero-weight options add surface and oriented normal supervision. Each validation saves optimizer, scheduler, local generator, CPU RNG, weights and curve for resumption. Nonfinite gradients stop a job with a failure log.

| ID | Field | Gate | Anchors |
|---|---|---|---|
| B0 | Coordinate MLP | None | None |
| BM | Width adjusted to D0 parameter count | None | None |
| B1 | Conditional softmax | None | Random |
| D0 / DF | Conditional softmax | Shared learned / fixed Gaussian | Random |
| D1 | Conditional softmax | Adaptive per-expert learned Gaussian | Random |
| DC | Conditional softmax | Adaptive per-expert learned Cauchy / RQ | Random |
| P0 / P1 | Conditional softmax | Shared learned Gaussian | FPS / CVT geometry-aware FPS |
| S0 / S1 | Separable softmax | None / shared learned Gaussian | Selected dev sampler |
| S2 | Separable softmax | Adaptive per-expert learned Gaussian | Selected dev sampler |
| L0 / L1 | Separable IID kernel | None / shared learned Gaussian | Selected dev sampler |
| L2 | Separable ORF kernel | Adaptive per-expert learned Gaussian | Selected dev sampler |

In addition to the original 300-step `reduced.yaml` study (`K=32`, `batch=128`, `32^3` extraction grid), `converged_dev.yaml`, `converged.yaml` and `converged_multi.yaml` evaluate a converged 1,000-step protocol (`K=64`, `batch=512`, `64` Eikonal queries, `width=48`, `regular_width=96`, cosine floor `1e-4`, `64^3` extraction grid and `10,000` surface samples). On the five development shapes (`converged_dev.yaml`), `P1` outperformed `P0` in validation MAE (`0.00838` versus `0.00906`) and occupancy IoU (`0.7951` versus `0.7730`), freezing `sampler: geometry` for the held-out `converged.yaml` (12 models) and `converged_multi.yaml` (7 fast models across seeds `0, 1, 2`, 210 runs) evaluations.

Development compared P0 and P1 on five shapes with seed 0 using the best validation MAE per shape. The lower mean fixed FPS for S and L before main evaluation. The reduced experiment uses K=32, d=D=32, R=128, width 32 for experts and four layers of width 64 for B0. It uses 300 steps with 128 labels and 32 extra Eikonal points per step, validation every 100 steps, a 32 cubed grid and 5,000 samples per surface. Models share the same budget. The recorded timed runs used seed 0 and a two-second target. The longest run reached 709 updates. The archived 20,000-step ceiling sets the original cosine horizon for reproducing this time-limited control. Elapsed time includes validation and interim checkpoint work. The final validation can overrun the target. Timed runs use the longer cosine horizon.

The ablation protocol fixes two development shapes, varies one factor at a time and preserves the base runs. The cost probe uses the default architecture, batch and K with eight steps and one validation on 37322. The course specifies a comparison on ShapeNet and Thingi10K. We chose 300 updates per fit for both datasets. The completed Thingi10K cohort uses reduced.yaml. The remaining ShapeNet cohort uses main.yaml, which inherits those settings. Authorized access is required before shape selection. The combined summary includes only available runs.

Run status and configuration live in the JSON files in results. Local run directories hold resolved settings, environment and source fingerprint in run.json, curve.json, best.pt, last.pt, mesh.ply and, for linear models, inference.pt. A matching completed job is skipped. Interrupted fits restart at the last validation. Use distinct experiment filenames for changed protocols. For parallel CPU runs assign disjoint shape shards with --parts N --shard I for I from 0 to N-1. Run the same matrix once without shard options afterward to collect rows. The recorded reduced run used six workers and timed runs used two. Each worker used one PyTorch CPU thread. Concurrent load affects elapsed times.

Use cpu_benchmark for batches of 1 and 1,024 with four warmups and 15 repetitions. The separate large_batch run used one warmup and three repetitions at 65,536 points for four K values. Both use frozen FP32 networks with the default widths on random spherical anchors. Timers synchronize device work. Scalar measurements disable autograd. Gradient measurements differentiate query chunks. Reported CPU memory is sampled process RSS during an additional warmed call. Native allocators retain memory across experiments. A zero delta is possible and brief peaks may be missed. The sampler's traced-memory measure has a different scope. The principal evidence for K independence is the structure of the exported field.

The first 180-step smoke trial missed the median control on the box. Its records are retained as smoke_initial.json and its original local folder was renamed runs/smoke_initial. The final synthetic run uses 540 steps. The research protocols were unaffected.

