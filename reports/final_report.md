# What local experts add to signed distance fields

**Module assignments from the project brief.** czj / lyc cover distance modulation, gyq / jyj cover anchor sampling, and gyq / glc cover linear attention. Baselines, data and evaluation are shared. These assignments describe planned responsibilities. The team must verify individual work and attribution for a course submission.

## Findings

A coordinate MLP achieved the lowest mean absolute signed-distance error on ten selected Thingi10K objects. The strongest occupancy and surface scores came from an exact softmax mixture with separable residuals and farthest-point anchors. A cached approximation reduced the dependence of query time on the number of experts, at a measurable cost to locality and field quality.

This report covers a **reduced CPU experiment**. Thingi10K contributed five development and ten evaluation objects. ShapeNetCore v2 contributed zero objects because the official download required approved access. The course specifies both datasets and leaves training duration open. We chose a common budget of 300 optimizer updates for each fixed-step fit. All reported real-object results apply to the selected Thingi10K cohort. [Execution ledger](../results/run_plan.json) · [Source repository](https://github.com/Lechen3438/moe-sdf)

## Design and evidence

For each object, a regular coordinate MLP predicts a scalar. The mixture predicts corrections to local tangent planes and combines them with normalized attention over K anchors. We study a learned Gaussian scale, a normal-variation weighting for farthest-point sampling and an alternative expert family whose residual separates into query and expert factors. This last change lets us aggregate all expert state before inference. The derivation distinguishes the course equations from the project design. [Method and complexity](../docs/method.md)

All methods share the same 200,000 labeled queries per shape, split within sampling stratum. The mixture also sees surface points and normals. We fit known geometry and score held-out positions on that geometry. Seed-averaged object scores receive equal weight. The reduced comparison uses K=32, R=128, D=32, 300 Adam steps, 128 labels and 32 Eikonal points per step. We evaluate on a 32³ extraction grid, 5,000 samples per surface and 20,000 uniform occupancy points. The three optimizer seeds give 30 fits per configuration. [Data protocol and IDs](../docs/data_protocol.md) · [Experiment settings](../docs/experiments.md)

## Thingi10K comparison

| Model | Shapes | Runs | Failed runs / meshes | MAE ± SD | IoU | Chamfer | F at 1% | Parameters | Seconds | Query µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 10 | 30 | 0 / 0 | 0.02705 ± 0.00684 | 0.44527 | 0.05412 | 0.25066 | 12801 | 0.93239 | 47.85287 |
| B1 | 10 | 30 | 0 / 0 | 0.04652 ± 0.00627 | 0.32146 | 0.08898 | 0.15925 | 6849 | 6.12519 | 178.46666 |
| D0 | 10 | 30 | 0 / 0 | 0.03773 ± 0.00973 | 0.44539 | 0.06403 | 0.24206 | 6850 | 6.26071 | 223.99316 |
| P0 | 10 | 30 | 0 / 0 | 0.03144 ± 0.01027 | 0.49945 | 0.04608 | 0.30679 | 6850 | 6.40432 | 211.25557 |
| P1 | 10 | 30 | 0 / 0 | 0.04026 ± 0.00898 | 0.42416 | 0.06762 | 0.20237 | 6850 | 6.46786 | 220.78333 |
| S1 | 10 | 30 | 0 / 0 | 0.03096 ± 0.01129 | 0.50226 | 0.04588 | 0.30999 | 7585 | 1.60886 | 161.75980 |
| L1 | 10 | 30 | 0 / 0 | 0.03394 ± 0.01137 | 0.45163 | 0.05142 | 0.28817 | 7585 | 1.86919 | 143.37777 |
| S0 | 10 | 30 | 0 / 0 | 0.05015 ± 0.00884 | 0.29355 | 0.10797 | 0.13664 | 7584 | 1.39831 | 123.23883 |
| L0 | 10 | 30 | 0 / 0 | 0.04213 ± 0.00626 | 0.35362 | 0.08876 | 0.18069 | 7584 | 1.67705 | 130.75277 |
| BM | 10 | 30 | 0 / 0 | 0.05386 ± 0.00964 | 0.29577 | 0.09907 | 0.17435 | 6717 | 0.88211 | 43.39580 |

MAE and Chamfer are in normalized length units. Lower values favor the model. Higher IoU and F-score indicate better geometry. The query column gives the mean of run-level median single-point times on an Apple M4 Pro CPU. The mesh failure count covers missing or invalid extractions. Open meshes are discussed below. [Full tables and ablations](tables.md) · [Per-shape and per-seed records](../results/reduced.json) · [Category summaries](../results/by_category.csv)

B0 had the lowest MAE at 0.02705. S1 reached IoU 0.5023 and Chamfer 0.04588, compared with 0.4453 and 0.05412 for B0. The paired S1 minus B0 MAE difference was +0.00391 with a 95% object-bootstrap interval of −0.00421 to +0.00961. L1's difference was +0.00689 with interval +0.00031 to +0.01228. Ten objects give limited precision, and related designs may further reduce independence. [Paired estimates](../results/paired.csv)

BM matched the conditional model closely in parameter count (6,717 versus 6,850). Its fixed-step MAE was 0.05386. In the separate one-seed timed comparison B0 reached 0.01984, BM 0.02031, S1 0.02305 and L1 0.02325. The coordinate models completed more updates. The nominal two-second budget includes validation, and final validation overshot the target by differing amounts. Actual means ranged from 2.04 to 2.64 seconds. This limits claims about equal-time rankings. [Timed fits](../results/timed.json)

![Latency and full-state tradeoffs](figures/tradeoffs.png)

The dashed lines connect nondominated operating points. At this small K, B0 was both faster and more accurate in MAE than every expert model. P0 offered lower full-state storage at 28,168 bytes, compared with 51,204 for B0. The L1 export took 59,524 bytes versus 49,028 bytes of full tensor state. The fixed table has a cost even when there are few experts.

## Distance and sampling

B1 and D0 use identical random anchors. Adding a learned scale reduced mean attention mass beyond distance 0.5 from 0.794 to 0.160. The effective expert count fell from 29.27 to 5.05, and MAE improved from 0.04652 to 0.03773. The average learned scale was 0.211. Across two development objects, fixed scales 0.1, 0.2 and 0.4 gave mean validation MAEs of 0.05769, 0.02726 and 0.02704. The learned setting reached 0.02657. Very local routing hurt both examples. Removing the tangent term increased mean validation MAE to 0.04658. [Development evidence](../results/ablation.json)

![Distance mass, Gaussian factors and development K sweep](figures/diagnostics.png)

The first panel sums normalized weights in distance bins. The middle panel evaluates the factor at the mean learned scale. The right panel shows the two fixed development objects. Most gains from increasing K on these objects occurred by 128 anchors.

At fixed K, Random, FPS and weighted FPS had mean audit P95 distances of 0.381, 0.272 and 0.334. High-variation coverage was 17.5%, 26.5% and 41.9%. Weighting favored detail but reduced global coverage relative to FPS. D0, P0 and P1 had MAEs of 0.03773, 0.03144 and 0.04026. The weighted strategy spent about 0.307 seconds on neighborhood statistics plus 0.031 seconds selecting anchors, compared with about 0.031 seconds for plain FPS. Setting the weight coefficient to zero recovered FPS. Positive coefficients 0.5, 1 and 2 all lost to plain FPS on both development examples. The five-object development comparison selected FPS before main evaluation. [Development results](../results/development.json)

![Candidate coverage and attention](figures/anchors.png)

For object 37275, blue points show the projected audit surface. Orange centers are anchors and their marker areas increase with attention at the black cross, a query at (0.3, 0.2, 0). Projection hides depth differences.

## What the cache changes

P0 to S1 changes the residual family while retaining exact attention. Average MAE moved from 0.03144 to 0.03096. S1 to L1 changes attention and retrains the model. MAE rose to 0.03394, and far mass rose from 0.113 to 0.530. These end-to-end differences include optimization effects.

A same-parameter check on the L1 fits produced mean absolute output disagreement of 0.08485 between exact softmax and the explicit feature kernel. The largest discrepancy between explicit and cached evaluations of the same features was below 0.000001. Caching preserved the finite-feature calculation. Most disagreement came from the kernel approximation.

For a frozen cost-probe checkpoint and five projection seeds, at scale 0.2 the mean kernel-versus-softmax error fell from 0.1993 at R=32 to 0.1309 at R=256. At R=256 it was 0.1781 for scale 0.1 and 0.0537 for 0.8. Wider gates eased the approximation on these uniform probes. In retrained development fits the best rank varied by object. Reducing D to 16 increased MAE on both shapes relative to D=32. [Frozen sweep](../results/approximation.json) · [Retrained ablations](../results/ablation.json)

![Frozen expert-count benchmark](figures/scaling.png)

At fixed default network width, R and D, the exported query state stayed at 105,988 bytes for K=32 through 2,048. The fitted log-log median single-query slope was −0.061 for L1 and 0.400 for S1. Timing noise explains why a constant-work path can have a negative fitted slope. The exported module contains no per-anchor tensors. The process RSS curves include retained allocator memory and previous measurements. They cannot isolate live query allocations.

At K=2,048, scalar median times were 82.7 µs cached and 711.8 µs exact. Cache construction took 991 µs, giving a crossover after about two queries with shared anchors. At K=32 the corresponding crossover was about 18 queries. For a 65,536-point batch at K=2,048, elapsed times were 0.306 and 8.685 seconds. The large-batch trial used only three timed repetitions under concurrent CPU load. Training rebuilds the table every step and retains K-dependent costs. [Scalar and gradient timings](../results/cpu_benchmark.json) · [Large batches](../results/large_batch.json)

## Geometry and failure cases

![Simple object, mesh, SDF, absolute error and gradient magnitude](figures/field-37620.png)

Object 37620 has 12 triangles. Columns compare the reference and three fitted fields from seed 0. The central slice uses z=0, with the black contour at signed distance zero. Each heatmap row uses a common color scale.

![Complex failure example](figures/field-37275.png)

Object 37275 has 18,594 triangles and the largest seed-0 L1 error. B0 fills the cavity, while the gated mixtures produce disconnected or truncated surfaces. Local field agreement can coexist with a bad zero set. All 300 reduced runs yielded a surface, yet 24 of 30 B0 and 26 of 30 L1 extractions were open. Resolution, limited optimization and predictions reaching the domain boundary all merit further investigation.

## Scope and conclusion

The clearest improvements were better routing locality from the learned distance gate and better overall coverage from ordinary FPS. Weighted sampling improved detail coverage at a measurable cost to global quality. The separable cache delivered fixed-size inference with a quality penalty at narrow scales. For this small-K workload the regular MLP remained a strong speed and MAE baseline.

The remaining course comparison is a matched ShapeNet replication once the data are available. The eight-step cost probe used frequent validation under concurrent CPU load. The short fits and coarse grid limit conclusions about convergence and fine geometry. The tests cover the algebra and implementation. [Limitations](../docs/limitations.md) · [Verification](../results/verification.json)

