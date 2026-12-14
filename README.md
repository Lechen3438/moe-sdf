# Local experts for signed distance fields

How much does a local tangent plane help a coordinate network? Can we keep that advantage when the expert count grows? This PyTorch project studies **Data Mining, Problem 2** by fitting a separate signed distance field to each known surface.

[Version comparison](docs/comparison.md)  ·  [Measured tables](reports/tables.md)  ·  [Model definitions](docs/method.md)  ·  [Experiment guide](docs/experiments.md)  ·  [Run ledger](results/run_plan.json)  ·  [Limitations](docs/limitations.md)

## Final models

The exact model **S3** gives each surface anchor a learned distance scale. The compact model **L4** learns where to place 128 spatial features and keeps a fixed-size inference cache. Both use surface normals during fitting. On the same 20 designs, each method had 1,000 updates and three seeds per object.

| Model | Surface anchors | Distance MAE ↓ | Volume IoU ↑ | Packed bytes |
|---|---:|---:|---:|---:|
| S3 · exact | 512 | 0.00241 | 0.943 | 191,808 |
| L4 · compact | 512 | 0.00384 | 0.918 | 79,168 |

[Accuracy and storage](docs/landmarks.md) · [Three-seed scores](results/centers_summary.csv) · [Matched surface reconstructions](reports/figures/example_centers.png) · [Inference measurements](results/deployment.csv)

## What changed relative to the earlier release?

On the [original ten test files](results/comparison_original.csv), mean absolute error fell from **0.007975 to 0.001893** at 1,000 updates. The earlier release used 64 anchors. Keeping that count and updating the training recipe brought the error to 0.003445. The final fit uses 512 anchors and costs more per step.

The original files represent three source designs. A separate comparison across 20 distinct designs found lower error on all 20 with the final recipe, at both 64 and 512 anchors. Each design is fitted separately. The test queries measure how well the field represents that surface.

| Evaluation set | Earlier recipe, 64 anchors | Final recipe, 64 anchors | Final recipe, 512 anchors |
|---|---:|---:|---:|
| Original ten files | 0.007975 | 0.003445 | **0.001893** |
| Twenty separate designs | 0.009448 | 0.004390 | **0.002408** |

Each entry is a mean absolute error. Lower is better. The first row uses the saved release as the reference. The second applies its settings to the same objects as the final model.

[How to read the comparison](docs/comparison.md) · [File-level evidence](results/comparison_files.csv) · [Independent designs](results/comparison_independent.csv)

## Start here

Run commands from the repository root. The measured environment used Python 3.12.8 on Apple silicon. The pinned dependencies target that environment. On other platforms, use a compatible PyTorch build and the editable install with development extras. In Windows PowerShell, use `python -m venv venv` and `.\venv\Scripts\Activate.ps1` for the first two commands.

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install -e '.[dev]'
moe-sdf doctor
python -m pytest -q
```

### Verify the published evidence without training

```bash
python scripts/check_results.py
python scripts/check_sources.py
moe-sdf summarize
```

The checker verifies the cohorts, source hashes, budgets, seed pairing, selected validation checkpoints, extraction records, numerical consistency and timing ratios. It recalculates summary metrics and bootstrap intervals. The summarizer builds CSVs, [measured tables](reports/tables.md) and statistical figures from the included JSON. Only the qualitative panels require local mesh files and checkpoints.

### Run the final models on one object

These commands download a verified mesh, regenerate its distance labels, fit one field at a time and compare six held-out scores and the selected checkpoint step against the public record. The two commands use the same design, training seed and 512 surface anchors.

```bash
python scripts/replay_fit.py --study centers --model S3 --shape-id 1716284 --k 512
python scripts/replay_fit.py --study centers --model L4 --shape-id 1716284 --k 512
```

The outputs stay under `output/replay/centers/`. Use [the paired example](docs/comparison.md#reproduce-a-pair) to compare the earlier and final training settings on an original test file.

### Check a trained example with NumPy

The Git checkout excludes trained weights. With the project installed, the following command downloads the gear mesh, prepares its queries once and rebuilds B0, S3, L3 and L4. It checks the selected steps and requires MAE and RMSE agreement within 0.000001. Floating-point differences on other platforms may prevent a strict match. Omit `--refit` to export from existing local landmark runs. Use a fresh output filename.

```bash
python scripts/export_portable.py --refit output/portable/rebuilt.npz
python src/moe_sdf/portable.py output/portable/rebuilt.npz
```

The separate companion archive also includes `output/portable/gear.npz`. It contains a single shared test split and the four frozen fields in the gear example, file 1146169. From the unpacked project root, run the following command in a Python environment with NumPy. It works offline without PyTorch or a package installation.

```bash
python src/moe_sdf/portable.py output/portable/gear.npz
```

The [standalone evaluator](src/moe_sdf/portable.py) reads numeric arrays with pickling disabled and checks all four MAEs and RMSEs against [the seed-0 ledger](results/centers.json). The expert fields have 512 training anchors, and the two landmark fields retain 128 feature rows.

### Replay the primary study

```bash
python scripts/replay_fit.py
```

This command retrieves one pinned mesh with `curl`, verifies its SHA-256, regenerates the labels, fits L3 on file 311329 with seed 0, then compares six test metrics and the selected checkpoint step with the public record. Its artifacts stay under `output/replay/thingi10k_confirm-311329-L3-0/`. To choose another primary job, pass `--shape-id`, `--model` and `--seed`. Add `--strict` on equivalent hardware to require absolute metric differences of at most 0.000001 and the same selected step.

To reproduce the comparison of initial scales with the same geometry and draws, run these two commands.

```bash
python scripts/replay_fit.py --model S2 --shape-id 113342
python scripts/replay_fit.py --study controls --model S3 --shape-id 113342
```

### Run the synthetic checks

```bash
moe-sdf smoke --device cpu
```

This fits a sphere and a box, scores validation-selected models and extracts meshes. It checks that both regular fields improve on the training-median predictor. The open planar patch is covered by a mathematical test. Checkpoints and results stay under `output/smoke/`, including `tables.md`. The published metrics are untouched. [Verification record](results/verification.json)

## Study design

The primary study covers **50 distinct Thingi10K designs, 12 model variants and three training seeds**. Each fit has 1,000 optimizer updates. The same ten-design subset supports additional conditional experts, higher anchor counts, equal-time training and high-resolution extraction. The original experiments remain available as historical comparisons. [Why the split changed](docs/data_protocol.md#data-source-and-design-audit)

A [follow-up study](docs/followup.md) tests the initialization of local scales, then checks it on **20 more designs**. A [supervision experiment](docs/normal_control.md) on **30 further designs** gives each method the same learning-rate search and access to surface normals during training. The [landmark study](docs/landmarks.md) adds **20 independent designs** and compares fixed and learned feature locations at two anchor budgets. The four groups contain **120 distinct designs**. Each design requires its own fit. Results are reported separately for each group.

<details>
<summary>Detailed findings and figures</summary>

![Raw signed distance error, volume IoU and mesh closure for each model, with optional box bounds](reports/figures/quality.png)

- **Local geometry helps.** With 64 anchors and identical training draws, learning one common distance scale (S1) reduced mean test MAE from 0.01025 for the regular MLP (B0) to 0.00879. Attention on anchors more than 0.5 units away fell from 80.5% without a gate to 17.6%. Removing the tangent plane raised MAE to 0.01133. [Paired comparisons](results/controls_paired.csv)
- **Equal initial scales are a useful default.** S3 learns one scale per anchor, all starting at 0.2. Its MAE was 0.00848 on the first 50 designs and 0.00924 on the next 20. It beat the shared scale on 41 of 50 and 17 of 20 designs. Its smaller lead over the spacing-based initialization on the 20-design replication remains uncertain. [Replication intervals](reports/figures/replication.png) · [Initialization example](reports/figures/example_initialization.png)
- **Supervision matters.** In the separate 30-design comparison, the regular model gained most from auxiliary normals. With the same normal targets and development tuning budget, S3 still reduced MAE from 0.00604 to 0.00453 and raised IoU from 0.809 to 0.870. S3 won on distance error for 26 of 30 designs. [Tuning and test data](reports/figures/normal_control.png) · [Paired differences](results/tuned_normal_paired.csv)
- **Diverse anchors matter.** Farthest-point sampling lowered MAE by 6.8% relative to random sampling at the same K. Adding four rounds of weighted centroidal relaxation improved coverage with an uncertain extra MAE gain. [Placement](reports/figures/coverage.png) · [Coverage and cost](results/sampling.csv)
- **Spatial landmarks allow a compact cache.** L3 reduced mean primary MAE by 12.4% relative to B0. Its packed rank-128 export uses 79,168 tensor bytes at every K. The exact shared-scale field needs only 60,736 bytes at 64 anchors but 189,760 at 512. A wider cache improves accuracy at an additional cost. [Inference](reports/figures/inference.png) · [Rank comparison](reports/figures/capacity.png)
- **Moving the landmarks improves accuracy at fixed cache size.** At 512 anchors, L4 reduced MAE from 0.00449 to 0.00384 relative to the fixed-center cache, winning on all 20 new designs. S3 at 512 anchors was more accurate on every design, reaching 0.00241 against 0.00573 for B0. L4 uses 79,168 packed bytes compared with 191,808 for S3. [Paired differences](results/centers_paired.csv) · [Storage and accuracy](reports/figures/centers.png) · [Matched reconstructions](reports/figures/example_centers.png)
- **At 128 query rows the two approaches are close.** Exact S3 with 128 anchors fits in 79,680 bytes. Its MAE of 0.00370 is slightly below L4 at 512 anchors. The paired interval for L4 minus S3 runs from −0.00011 to 0.00040. This additional comparison matches the number of rows used at inference. The two models have different training budgets and geometry. [Row control](results/row_budget_paired.csv) · [Fitted fields](reports/figures/deployment.png)
- **The inference advantage depends on the anchor budget.** With 512 anchors and batches of 1,024 points, packed L4 gave median paired speedups of 1.72× for values and 1.81× for gradients over packed S3. At 64 anchors it was slower on most designs. Relative to S3 at 128 anchors, the 512-anchor cache's batch speed ratio was 1.00×. [Fitted timings](results/fitted_inference_summary.csv) · [Deployment trade-offs](results/deployment.csv)
- **A short training budget changes the ranking.** With a nominal five seconds on ten of the landmark designs, B0 completed about 1,822 updates and had the lowest MAE (0.00377). S3 at 512 anchors averaged just 251 updates and reached 0.00581. L4 achieved 0.00470 and the highest volume IoU (0.877). This comparison covers one seed and excludes anchor preparation. [Elapsed-time comparison](results/clock_centers_summary.csv)
- **Extraction can change the conclusion.** A 64³ cube missed the interior of one thin object after applying the known box bound. The same number of queries on a padded per-axis grid gave 1,800 closed meshes out of 1,800. A small hole still disappeared. [Thin-object example](reports/figures/thin_grid.png)

</details>

## Reproduce the study

Use a fresh checkout for a full rerun. Real-data preparation requires libigl, included in the development extras. Training generates local artifacts and replaces the corresponding measured result files. A dry run only writes a separate plan. The version comparison reuses the original, archived scores from the repository.

```bash
python scripts/fetch_thingi.py
python scripts/fetch_thingi.py --confirm
python scripts/fetch_thingi.py --replication
python scripts/fetch_thingi.py --normal-control
python scripts/fetch_thingi.py --centers
moe-sdf prepare --dataset thingi10k
moe-sdf prepare --dataset thingi10k_confirm
moe-sdf prepare --dataset thingi10k_replication
moe-sdf prepare --dataset thingi10k_normals
moe-sdf prepare --dataset thingi10k_centers
python scripts/audit_designs.py
moe-sdf run-matrix --config configs/experiments/main.yaml --dry-run
```

The manifests contain the historical 15 files and four separate cohorts of 50, 20, 30 and 20 designs. Read the [selection and query protocol](docs/data_protocol.md) before changing them.

For a single manually configured fit after preparation, run the following command. Add `--resume` to continue from a saved validation visit. The output is under `runs/manual/`.

```bash
moe-sdf train --config configs/experiments/main.yaml --dataset thingi10k_confirm --model L3 --shape-id 311329 --seed 0
```

To regenerate the study from scratch, run the following experiments.

```bash
python scripts/run_shards.py kernel_dev --workers 4
moe-sdf frozen-sweep
python scripts/run_shards.py dev_scale --workers 4
python scripts/run_shards.py main --workers 4
python scripts/run_shards.py subset --workers 4 --parts 10
python scripts/run_shards.py higher_k --workers 4
python scripts/run_shards.py rank_budget --workers 4
python scripts/run_shards.py controls --workers 4
python scripts/run_shards.py replication --workers 4
python scripts/run_shards.py tuning_distance --workers 4
python scripts/run_shards.py tuning_normal --workers 4
python scripts/run_shards.py rates_distance --workers 4
python scripts/run_shards.py rates_normal --workers 4
python scripts/freeze_rates.py
python scripts/run_shards.py tuned_distance --workers 4
python scripts/run_shards.py tuned_normal --workers 4
python scripts/run_shards.py centers_dev --workers 4
python scripts/run_shards.py sensitivity --workers 4
python scripts/run_shards.py centers --workers 4 --parts 20
python scripts/run_shards.py row_budget --workers 4 --parts 20
python scripts/run_shards.py resolution --workers 4
python scripts/run_shards.py normal-resolution --workers 4
python scripts/run_shards.py centers-resolution --workers 4 --parts 20
python scripts/run_shards.py box-grid --workers 4
python scripts/audit_export.py
python scripts/audit_export.py --study centers --workers 4
```

The full study requires many CPU hours. The sharding helper runs disjoint jobs, captures worker logs and collects the results. Lower `--workers` on smaller machines. Completed matching runs are reused. Run the timing controls separately after the parallel jobs have finished.

```bash
moe-sdf run-matrix --config configs/experiments/matched_time.yaml
moe-sdf run-matrix --config configs/experiments/clock_distance.yaml
moe-sdf run-matrix --config configs/experiments/clock_normal.yaml
moe-sdf run-matrix --config configs/experiments/clock_centers.yaml
moe-sdf benchmark --config configs/experiments/inference.yaml
moe-sdf benchmark --config configs/experiments/dense_inference.yaml
moe-sdf benchmark --config configs/experiments/rank256.yaml
moe-sdf benchmark --config configs/experiments/rank512.yaml
python scripts/benchmark_fits.py
python scripts/audit_checkpoints.py
moe-sdf summarize --examples
python scripts/check_results.py
```

The checkpoint audit verifies local training curves, source hashes, extraction records and required outputs. It records validation scores and checksums without publishing any weights. [Learning curves](reports/figures/training.png) · [Supervision comparison](reports/figures/normal_control.png) · [Historical protocols](docs/experiments.md#historical-evidence) · [Audit of PR 1](docs/review.md)

### Optional version comparison

The [supplementary comparison](docs/comparison.md) uses completed runs on the original and landmark cohorts. The [primary verification record](results/verification.json) describes the frozen study. To rebuild the three supplementary CSV files from the stored scores, run `python -m moe_sdf.comparison`. To refit the additional models after preparing the inputs, use the commands below.

```bash
python scripts/run_shards.py original_budget --workers 4
python scripts/run_shards.py original_rate --workers 4
python scripts/run_shards.py original_final --workers 4
python scripts/run_shards.py earlier_recipe --workers 4
python scripts/run_shards.py architecture_check --workers 4
python -m moe_sdf.comparison
```

## Inspect a fitted object

After running the [primary study replay](#replay-the-primary-study), use its selected checkpoint to export the raw field.

```bash
FIT=output/replay/thingi10k_confirm-311329-L3-0/fit/best.pt
moe-sdf export-mesh --checkpoint "$FIT" --resolution 128 --output output/raw.ply
moe-sdf export-cache --checkpoint "$FIT" --packed --output output/landmarks.pt
```

The standalone export retains the query and basis networks and the normalized feature rows. Omit `--packed` for the direct ratio of aggregated features or add `--fp64` for double precision. Choose a new output filename each time. To query the trusted snapshot just created, run this example from the same environment.

```python
import torch

field = torch.load("output/landmarks.pt", map_location="cpu", weights_only=False)
x = torch.tensor([[0.2, 0.1, 0.0]], dtype=next(field.parameters()).dtype, requires_grad=True)
s = field(x)
gradient, = torch.autograd.grad(s.sum(), x)
print(s.detach(), gradient)
```

After full data preparation and training, use the primary paths for reevaluation and optional geometry-aware extraction.

```bash
FIT=runs/main/thingi10k_confirm-311329-L3-0/best.pt
moe-sdf evaluate --checkpoint "$FIT" --split test
moe-sdf export-mesh --checkpoint "$FIT" --resolution 64 --box-grid --output output/padded.ply
```

`--box-bound` projects the field onto a known geometric lower bound on the standard cube. `--box-grid` also changes the grid spacing along each axis. Both require the corresponding prepared input. The primary field scores use neither change.

## Code map

| Component | Where to look |
|---|---|
| Field definitions, gate variants and cache derivation | [Models](src/moe_sdf/models.py), [attention](src/moe_sdf/attention.py), [method](docs/method.md) |
| Source checks, winding-number audit and sampling | [Preparation](src/moe_sdf/data.py), [sampling](src/moe_sdf/sampling.py) |
| Configuration, per-object fitting and recovery | [Defaults](configs/default.yaml), [training](src/moe_sdf/training.py), [matrix](src/moe_sdf/matrix.py) |
| Extraction, frozen checks and performance | [Evaluation](src/moe_sdf/evaluation.py), [diagnostics](src/moe_sdf/diagnostics.py), [benchmarks](src/moe_sdf/benchmark.py) |
| Paired analysis and plots | [Version comparison](src/moe_sdf/comparison.py), [Statistics](src/moe_sdf/evidence.py), [reports](src/moe_sdf/report.py), [figures](src/moe_sdf/figures.py) |
| CLI and checks | [Commands](src/moe_sdf/cli.py), [tests](tests), [experiment guide](docs/experiments.md) |

Local `runs/` folders contain full restart checkpoints, best weights, learning curves, meshes and standalone linear inference snapshots. Keep raw meshes, checkpoints, local environments and credentials out of commits. Only deserialize full Python snapshots from trusted runs. Use a branch and a pull request to propose changes.
