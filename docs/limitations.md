# Limits of the evidence

## What the sample represents

The primary unit is one screened Thingi10K design, fitted independently. Development files and earlier evaluation designs were excluded. The five bands balance triangle counts in the selected sample. They do not reproduce the source collection's frequencies. Removing repeated Thing IDs and near-matching summaries reduces dependence, but similar designs can still survive. Results on clean, oriented solids do not establish performance on open or noisy scans.

The historical ten-file comparison has only three design IDs. One contributed development examples. Its numbers are useful for tracking the implementation. Use the 50-design study for the main comparison. The secondary experiments reuse ten of those designs. Their estimates are correlated with the primary results.

## What accuracy measures can miss

The regular network sees coordinates and supervised distances. Expert models also store information from surface positions and outward normals. Counting trainable parameters alone omits this geometric advantage. The optional box constraint adds three known half-extents to every family. It can remove false occupancy outside the box but cannot restore missing interior structure.

The 30-design experiment gives both families identical surface-normal targets in one arm and chooses learning rates from a common grid. This reduces the disparity in supervision. Their representations still differ, since fixed anchors and tangent terms survive inside the expert construction. The development file count is small, and the search grid was extended after observing its first boundary optima. The choices were frozen before drawing the 30 designs.

Two development files, 36069 and 36086, share source design 11322. Reweighting the five files to give their four source designs equal weight selected the same rates in all eight comparisons. Omitting one design at a time preserved 29 of 32 decisions. The [selection sensitivity](../results/tuning_by_design.csv) uses validation data only. The held-out studies keep the original selections.

Low distance MAE can coexist with poor topology. Uniform-cube IoU can be noisy for an object with very few interior probes. File 168075 has only 13 of 20,000. The 64³ full-domain grid has no sample plane within its thinnest dimension. After observing that failure we evaluated a separate padded per-axis grid. Its improvement is exploratory. A watertight prediction can still lose holes, connected components, sharp creases and fine relief.

A failed extraction has no defined Chamfer or normal score. We report failure counts and measure surface quality on successful extractions. When failure rates differ, compare **paired successes and coverage together**. The limited surface sample size and grid spacing affect absolute metrics. The resolution check uses 100,000 points per surface at both resolutions.

## What the comparisons isolate

The primary training budget fixes optimizer steps and labeled draws. It does not establish asymptotic convergence. The elapsed-time check uses fewer designs and one seed. The adaptive gate changes its initialization and optimization rate as well as its parameter count. The two-by-two feature study isolates the effect of orthogonal versus independent projections conditional on a gate policy. L3 uses a different spatial estimator and shared scale.

The reported bootstrap intervals resample designs inside fixed bands. They do not correct for multiple comparisons. Similar point estimates or an interval containing zero cannot establish equivalence. The five-object feature and size sweeps are development diagnostics. The comparison of scale initialization was motivated by an outcome in the primary study. The separately selected 20-design replication tests its generality within the same collection. The rank comparison at 512 anchors is exploratory and reuses the initial ten-design subset.

Learning landmark locations trades a fixed integration scheme for an adaptive positive feature map. It increases the number of trainable parameters and does not guarantee smaller softmax approximation error. The separate landmark cohort evaluates fitted distance fields. All expert models share rates selected for 64 anchors even when trained at 512. No claim about an optimal rate at the larger budget follows.

## Computation and precision

Fixed-size inference assumes a fixed feature rank, network width and basis dimension. Model construction, candidate processing, optional adaptive initialization, optimization and cache building still depend on the expert count. Packed exact attention can be faster or smaller at modest K. Timing depends on batch size, thread count, implementation and hardware. The batch benchmark uses controlled synthetic query inputs. Training times under concurrent load should not be used as single-job latency estimates. CPU memory sampling can miss short-lived allocations. No GPU throughput or peak VRAM claim is made.

In the 1,125 frozen feature comparisons, one of 1,728,000 spatial derivative components exceeded the FP32 mixed tolerance of absolute 0.00001 plus relative 0.0001. It occurred with the independent map at rank 256 on development file 34785. The largest absolute gradient discrepancy over the sweep was about $2.15\times10^{-5}$ in FP32 and $1.07\times10^{-13}$ in FP64. Denominator safeguards never activated. These checks quantify rounding in cache evaluation. They cannot bound the separate error of approximating softmax.

In the one discrepant component, the explicit and cached FP32 derivatives were −0.03480506 and −0.03479123. Both were within the same tolerance of the FP64 reference, −0.03480185. Across the full sweep, comparing each FP32 implementation separately to direct FP64 found eight misses in the explicit path and nine in the cache. This measures precision loss in the feature map as well as the contraction. The [precision summary](../results/frozen_features_summary.csv) breaks the counts down by map and rank.

We separately evaluated the [packed L3 export](../results/packed_export_summary.csv) for all 150 primary fits. All six million distances met the mixed FP32 tolerance relative to the reference cache. No uniform occupancy decision changed. For nine million test gradient components, 28 differences exceeded that tolerance. The maximum absolute difference was about $1.99\times10^{-5}$. Against direct FP64, the reference and packed implementations had four and 35 misses respectively. In FP64, the packed versus explicit maximum gradient difference was below $6\times10^{-14}$. The `--fp64` export supports derivative-sensitive applications at the cost of larger storage and different query timing.

The [independent landmark check](../results/centers_precision.csv) compares the two exports for another 240 fields. All 9.6 million FP32 distances met the same tolerance with no occupancy changes. Of 14.4 million gradient components, 292 exceeded tolerance. The largest absolute difference was about 0.0000401. In FP64, the worst gradient discrepancy against the explicit finite kernel was below $10^{-13}$. The [row-matched control](../results/row_budget_paired.csv) was added after viewing the larger anchor comparison. It estimates a more similar query budget without matching the training resources.

## Reproducibility

Raw meshes, processed arrays, optimizer states and exported networks remain local. Published JSON contains the source IDs, seeds and configuration necessary to reconstruct the study. The one-object replay verifies selected metrics in an isolated directory. Dependency and hardware changes can shift floating-point training trajectories. Load full Python model snapshots only from trusted runs.
