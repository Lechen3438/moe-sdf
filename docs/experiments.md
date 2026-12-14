# Experiment ledger and reproduction

The [measured tables](../reports/tables.md) and [run counts](../results/run_plan.json) are generated from the per-fit JSON. All paths below are relative to the repository root.

## Models

| ID | Residual and attention | Modulation | Anchor selection |
|---|---|---|---|
| B0 | Coordinate MLP | None | None |
| BM | Coordinate MLP, width matched to S1 in the primary study | None | None |
| B1 | Conditional MLP, softmax | None | Random |
| DF / D0 | Conditional MLP, softmax | Fixed / learned shared Gaussian | Random |
| D1 / DC | Conditional MLP, softmax | Adaptive Gaussian / rational quadratic | Random |
| P0 / P1 | Conditional MLP, softmax | Learned shared Gaussian | FPS / geometry-aware |
| MI / MF | Conditional MLP, softmax | Learned / fixed shared Gaussian in spacing units | Random |
| MP | Conditional MLP, softmax | One Gaussian scale per anchor in spacing units | Random |
| MA / MAP | Conditional MLP, softmax | Tangential and normal scales, shared / per anchor | Random |
| MM | Conditional MLP, softmax | Monotone network of distance | Random |
| MK | Conditional MLP, softmax | As MI, 16 nearest anchors per query | Random |
| I0 | Tangent planes only, zero content score | Fixed shared Gaussian in spacing units | Random |
| S0 | Separable, exact softmax | None | CVT |
| SR / SF / S1 | Separable, exact softmax | Learned shared Gaussian | Random / FPS / CVT |
| S2 | Separable, exact softmax | Adaptive Gaussian | CVT |
| S3 | Separable, exact softmax | A learned scale per anchor, all starting at 0.2 | CVT |
| SFix | Separable, exact softmax | Fixed shared Gaussian | CVT |
| SNoPlane | Separable residual only, exact softmax | Learned shared Gaussian | CVT |
| L0 | Separable, positive IID features | None | CVT |
| L1 / L1O | Separable, IID / orthogonal features | Shared Gaussian | CVT |
| L2I / L2 | Separable, IID / orthogonal features | Adaptive Gaussian | CVT |
| L3 | Separable, orthogonal content plus Sobol spatial landmarks | Shared Gaussian | CVT |
| L4 | As in L3 with learned spatial locations, keeping the initial quadrature weights | Shared Gaussian | CVT |

The M variants and I0 use the [pluggable router](method.md#pluggable-routers-in-spacing-units). [modulation_dev.yaml](../configs/experiments/modulation_dev.yaml) plans them on the five development objects with three seeds. [Results](modulation.md#development-results) cover 165 fits. CVT denotes four weighted medoid updates starting from FPS. The table describes the current study. In earlier experiments the S and L variants use the sampler in the archived configuration. [Method details](method.md) include the formulas, initializations and memory costs.

## Primary training protocol

[main.yaml](../configs/experiments/main.yaml) inherits its optimization budget through `converged_multi`, `converged_dev` and `development`. The defaults live in [one file](../configs/default.yaml). Named variants are resolved in [model_config](../src/moe_sdf/models.py) before logging or fitting. The training data and evaluation protocol are defined in [data_protocol.md](data_protocol.md).

- Each fit receives 1,000 Adam updates with 512 supervised samples and 64 additional uniform Eikonal points per update. That is 512,000 labeled draws **with replacement** from 160,000 training points and 64,000 Eikonal probes. Each run uses a generator seeded independently of parameter initialization. Data seed 42, training seeds 0–2, training draw seeds 1000–1002 and projection seed 17 are fixed.
- The objective is mean absolute signed distance error plus 0.1 times the mean squared deviation of the gradient norm from one. Surface and normal losses are disabled in the primary study. Gradients through the Eikonal term use automatic differentiation. Nonfinite gradients abort the fit with a failure record.
- The base learning rate follows cosine decay from 0.001 to 0.0001. The adaptive scale group starts at 0.005. Validation occurs every 200 updates. Select the lowest validation MAE, breaking ties in favor of the earlier checkpoint. Test queries have no role in selection. These are finite-budget results. The historical filename `converged` does not certify convergence.
- The main architecture uses $K=64$, $R=128$, $d=D=32$, temperature 1, hidden width 48, and FP32. The regular width is 96 for B0 and 69 for BM. The latter has 14,836 parameters compared with 14,673 for S1 and L3. B0 has 28,417. The primary grid is 64³ with 10,000 samples per surface.
- Sampling and data preparation precede the training timer. The training time includes intermediate validation and checkpoint writes, excluding the last save. The first validation MAE at or below 0.02 defines the threshold time. `reached` counts successful crossings, and average threshold time conditions on those runs. Parallel throughput depends on operating system load.

## Comparisons and controls

| File in results | Design | Purpose |
|---|---|---|
| `kernel_dev.json` | 5 development objects × 7 models × 3 seeds | Assess the feature map before primary evaluation |
| `frozen_features.json` | 15 frozen S1 checkpoints × 3 feature families × 5 ranks × 5 projections | Isolate approximation at identical learned parameters |
| `dev_scale.json` | 5 development objects × 2 models × 4 additional anchor counts, seed 0 | Evaluate $K=32,128,256,512$. Reuse the 64-anchor row from kernel development |
| `main.json` | 50 distinct designs × 12 models × 3 seeds | Compare the regular fields, gates, samplers and caches |
| `controls.json` | Same 50 designs × 3 controls × 3 seeds | Isolate initial scale, shared scale learning and the tangent term |
| `replication.json` | 20 new designs × 6 models × 3 seeds | Check the gate comparison, baseline and two caches on new source IDs |
| `tuning_*.json` and `rates_*.json` | 5 development files × 4 fields × 6 rates × 3 seeds for each loss | Choose one learning rate per architecture and loss using validation only |
| `tuned_distance.json` and `tuned_normal.json` | 30 additional designs × 4 fields × 3 seeds for each loss | Test whether the comparison holds with retuning and access to surface normals for all architectures |
| `centers_dev.json` | 5 development objects × 3 seeds | Check learned landmark locations at the fixed L3 rate |
| `sensitivity.json` | 5 development objects × 17 configurations × 3 seeds | Vary one factor at a time and repeat the S3 and L4 defaults as paired controls |
| `centers.json` | 20 new designs × 7 model and anchor combinations × 3 seeds | Compare B0 with S3, L3 and L4 at K = 64 and 512, with R = 128 for both caches |
| `row_budget.json` | Same 20 designs × 1 field × 3 seeds | Fit S3 with 128 anchors to match the number of query rows in L4 |
| `original_budget.json`, `original_rate.json` and `original_final.json` | 10 original files × 10 settings × 3 seeds | Trace the model, rate, normal loss and anchor count against the archived scores |
| `earlier_recipe.json` and `architecture_check.json` | 20 landmark designs × 6 settings × 3 seeds | Repeat the earlier recipe and match each earlier model to the final training conditions |
| `centers_export.json` | All 240 L3 and L4 fits in this study | Recheck export precision and measure center displacement for both anchor budgets |
| `clock_centers.json` | First two designs per band × 4 fields, seed 0 | Five-second control for the landmark study at K = 512 |
| `clock_distance.json` and `clock_normal.json` | First two new designs in each band × 4 fields × 1 seed for each loss | Check both objectives with the selected rates under five-second budgets |
| `validation_selection.csv` | 150 primary and 60 replication decisions | Keep the S1 or S2 checkpoint with lower validation error per seed. Charge both fits |
| `subset.json` | 10 selected designs × 5 extra models × 3 seeds | Add B1, D0, P0, P1 and L0. Reuse the same design/seed controls from main |
| `higher_k.json` | Same 10 designs × 2 models × 2 additional budgets × 3 seeds | Compare S1 and L3 at 128 and 512 anchors against the 64-anchor fits |
| `rank_budget.json` | Same 10 designs × 2 additional feature ranks × 3 seeds | Compare L3 at ranks 128, 256 and 512 with S1 at 512 anchors |
| `rank256.json` and `rank512.json` | K = 512, two batches and both value and gradient queries | Measure the additional cost of wider features alongside the same packed S1 reference |
| `matched_time.json` | Same 10 designs × 8 models, seed 0 | Match elapsed training time on one CPU worker |
| `resolution.json` | Same 10 designs × 5 models, seed 0 | Compare frozen meshes with 100,000 samples per surface |
| `normal_resolution.json` | 30 designs × 4 models, seed 0 | Compare five grid conditions for the models trained with normals |
| `centers_resolution.json` | 20 designs × 4 models, seed 0 | Compare the same five grid conditions for B0 and the expert models with 512 anchors |
| `box_grid.json` | Every primary fit, no retraining | Diagnose missed thin objects using the same 64³ point count and a padded box |
| `packed_export.json` | All 150 primary L3 fits | Compare reference and packed values on 40,000 probes and derivatives on 20,000 test coordinates per fit |
| `inference.json` and `dense_inference.json` | Frozen, controlled timing runs | Separate packing, cache construction, snapshot loading, scalar queries and input gradients |
| `fitted_inference.json` | 20 designs × 8 seed-0 fields × 2 batches × 2 query types | Time trained models on the same held-out inputs per design |

The sampler was fixed from the earlier 1,000-update **development** comparison. P1 achieved mean validation MAE 0.00838 versus 0.00906 for P0. The current study retains random and FPS controls under the same S architecture. L1O and L2I isolate the effect of changing the projection family. L3 also changes the way spatial coordinates enter the features. The higher-K decision followed the five-object development sweep and is secondary. The padded-grid diagnostic was added after observing a thin-object failure. Neither changes the primary ranking criterion.

The [follow-up plan](followup.md) was recorded after the primary analysis and before fitting the added models. It tests one-factor controls on the original 50 objects and a subset of the comparisons on a separate cohort. SFix stores its fixed scale as a frozen parameter. Its parameter count includes that one scalar. The two-fit selector compares validation scores only. Ties select S1. It keeps one model at inference and has no parameter-sharing benefit during fitting.

In the frozen study we fix 512 evenly spaced validation coordinates for each shape. Each projection is evaluated explicitly over K experts, using the exported cache, and against exact softmax. The reported field gap is mean absolute deviation from exact predictions. Attention total variation is half the sum of absolute weight differences. The gradient gap averages the L2 norm of the difference from the exact spatial gradient. Numerical cache discrepancies instead compare the **same finite kernel** in direct and aggregated form. FP64 repeats diagnose floating-point error.

The [normal control](normal_control.md) gives every architecture the same candidate rates, training samples and model-selection procedure. The separate generator for auxiliary normals consumes no draws from the distance or Eikonal stream. `results/tuning.csv` lists all development scores. Run `python scripts/freeze_rates.py` to compare the eight selected settings with the committed configurations. Adding `--write` regenerates those configurations from development data.

The six-rate comparison selected 0.006 for B0 and 0.008 for S1, S3 and L3 in **both** arms. The scale multiplier for S3 remains five. Each arm has the same selected rates, so the change in supervision can be isolated within each model. At the largest candidate rate of 0.016, three distance-only development fits had no extractable mesh. Their distance errors enter the selection calculation. The failed extractions appear in [the tuning table](../results/tuning.csv).

The time control uses the first two manifest entries per band. Each fit receives a nominal five seconds after preparation and model initialization. The first architecture rotates across designs. The scheduler decays the learning rate by **elapsed fraction** and targets five validation opportunities, with a safety cap of 4,000 updates. A final update or validation can overrun the target. Use the recorded time and step counts. Different architectures consume different amounts of supervision under this protocol. [Learning curves](../results/learning.csv) compare the very same objects and seed at fixed steps and fixed time.

The [last study](landmarks.md) fixes the normal-arm settings before testing learned centers. It inherits the L3 learning rate for L4. At a given anchor budget the two cache models differ only in whether the landmark locations can move. Their three-dimensional displacements are Euclidean distances from the initial locations. The mean is computed over all 128 centers per fit and then over seeds and designs. Every packed L4 field uses the same operations and array sizes as packed L3. The speed benchmarks time that shared path with initialized weights. The [deployment data](../results/centers_export_summary.csv) are from the trained fields.

## Timing and storage

The dedicated inference comparison uses one CPU thread, FP32, shared uniform-cube inputs, and the same fixed normals on a radius-0.9 sphere at each K. The model parameters use a controlled initialization to isolate the computational cost. The two MLPs are timed at the primary comparison point only. Exact S1, S2 and S3 use packed keys and values. L2 and L3 use self-contained frozen aggregates. L3P packs L3 into a softmax over the fixed feature rows. Batch chunking at 2,048 points and output reassembly are the same across methods. We measure forward passes under `no_grad` and spatial derivatives separately.

Batches of 1 and 1,024 use five warm-ups and 21 timed calls. Batches of 65,536 use two warm-ups and five timed calls. Each expert variant covers K from 32 through 2,048 in powers of two. Device work is synchronized. The median, P95 and points per second are recorded. The secondary timing table is [inference_summary.csv](../results/inference_summary.csv).

- `build_s` is the tensor preparation cost. It measures packed key/value formation or aggregate construction with fitted parameters already present. `freeze_s` includes making the standalone snapshot. `load_s` loads an in-memory serialization of a trusted snapshot and excludes disk I/O.
- `full_bytes` counts the tensors in the trainable field including buffers and projections. `hot_bytes` counts packed or exported inference tensors. `snapshot_bytes` includes serialization overhead. The exact model can drop its diagnostic random matrix during packing. The optional bounding box costs another 12 bytes.
- CPU peak RSS and incremental RSS are sampled during a separate warmed call. An allocator can reuse storage. Sampling can miss brief peaks. A zero observed increase is possible. The export structure and the tensor-shape tests provide the direct evidence for constant dependence on K.
- The crossover column uses the difference in preparation costs for a pair with identical anchor selection. A blank means the cached median fails to beat the packed median. It excludes fitting, sampling and file loading.

The [scaling table](../results/scaling.csv) estimates an ordinary least-squares slope of log median time, preparation cost or tensor storage against log K. It also lists the last observation divided by the first. A limited range of measurements can show a near-zero slope even for a nonconstant operation when fixed costs dominate. The [implementation analysis](method.md#end-to-end-cost) specifies which arrays actually depend on the number of anchors.

The [fitted-field control](../results/fitted_inference_summary.csv) runs independently on 160 seed-0 checkpoints. It uses the held-out points at the midpoints of 1 or 1,024 equal-length index intervals in each 20,000-point test array. The one-point sample selects the middle test point. Inputs match across models within designs. The order of the eight fields rotates by design. With five warm-up calls and 21 measurements per cell, we record each field's median and P95. Across designs, each reported timing or throughput is a median of the corresponding per-design statistic. Speedup is the median of the paired exact S3 time divided by the packed landmark time at the same K. The equal-rows speedup uses S3 at 128 anchors as the denominator of the throughput ratio, so it equals the latency of S3 at 128 divided by the latency of the packed field. The crossover median includes only cases with a positive time saving. The table also counts such cases.

The [deployment table](../results/deployment.csv) joins time, storage and the accuracy of the same fitted snapshots. It uses seed 0 for all eight choices, including the packed predictions for L3 and L4. A field lies on a two-objective Pareto frontier when no other field has both lower or equal MAE and lower or equal cost, with at least one strict improvement. Each cost column defines a separate frontier. These are comparisons of point estimates.

## Reproduction and recovery

Use the [README commands](../README.md#reproduce-the-study). `scripts/run_shards.py` assigns independent CPU workers and consolidates the per-fit records on success. Adjust `--workers` to available capacity. `--parts` can exceed the number of workers. Logs live under `output/shards/`. For manual sharding, use `moe-sdf run-matrix --config configs/experiments/main.yaml --parts N --shard I` for each I from zero through N minus one. Run the same experiment without sharding once to collect. Run timing studies on an otherwise idle device.

Each local `runs/<experiment>/<dataset>-<id>-<model>-<seed>/` contains `run.json` with settings, environment and a package digest, `curve.json`, `best.pt` and `last.pt`. The last checkpoint stores model, optimizer, scheduler, random states and elapsed time. Meshes and frozen linear snapshots are written alongside the weights. Secondary mesh comparisons use their own folders. These artifacts and input data stay local.

`python scripts/audit_checkpoints.py --study main` checks one set of local artifacts. Without `--study` it checks the studies in the primary checkpoint ledger and rebuilds [the validation histories](../results/training_history.json). That file records a source digest, environment, best and restart checkpoint checksums and all validation visits per fit. `scripts/check_results.py` reproduces the checkpoint choice and first threshold crossing from those histories without reading weights. SHA-256 identifies a file in the measured run. Equivalent training on a different machine can produce different weight bytes.

The [source ledger](../results/source_versions.json) links the recorded fits to Git revisions by hashing the concatenated bytes of the top-level Python files in `src/moe_sdf` in filename order. `python scripts/check_sources.py` checks those counts in the distributed archive. Add `--git` in a full clone to hash the referenced revisions directly. The first 105 development fits predate the first matching source snapshot. A separate replay from the same prepared arrays reproduced every selected tensor, every selected step and all 12 reported quality metrics exactly. Timing and serialization bytes are excluded from that comparison. The ledger describes the published study and should be checked before replacing training histories with new runs.

A dry run writes `results/<name>.plan.json`. An actual rerun skips completed matching records, resumes interrupted fits at the last saved validation and preserves incompatible completed records. Use a distinct configuration filename when changing the protocol. A standalone `train` command needs `--resume` to resume a manual run. Rebuild summary tables with `moe-sdf summarize`. Add `--examples` only when local primary weights, meshes and processed data are present.

The [supplementary version comparison](comparison.md) stores its five matrices separately from the primary checkpoint ledger. Run `python -m moe_sdf.comparison` to format their score tables from the saved rows.

## Historical evidence

The original archive contains 300 reduced fits at 300 updates with 32 anchors, a 32³ grid and 5,000 samples, plus 80 short time-budget controls and 44 development ablations. Its sampler was selected from five development files using the earlier weighted-FPS code. Use [the historical revision](https://github.com/Lechen3438/moe-sdf/tree/2fb3e6f) to reproduce those exact definitions.

The [first merged extension](https://github.com/Lechen3438/moe-sdf/pull/1) introduced the 1,000-update protocol, adaptive scales, orthogonal blocks and centroidal sampling. The 120 single-seed rows and 210 multi-seed rows overlap in object, model and seed. They are separate archived experiments. Avoid adding them as independent evidence. The two earlier synthetic timing logs remain in the [archived revision](https://github.com/Lechen3438/moe-sdf/tree/aed7b42d25adc05e02a818de07f7fbbf4dd8d5d6/results). Historical one-query and scaling plots use different inference implementations. The updated comparison uses the packed exact baseline throughout.
