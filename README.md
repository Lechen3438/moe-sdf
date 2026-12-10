# Mixture-of-Experts Signed Distance Fields

A reproducible PyTorch study for Data Mining, Problem 2. The task is to compress a known surface into a signed field. Each object gets its own model. The repository contains running code, measurements and a [research report](reports/final_report.md).

**Study status.** In addition to the initial 300-step reduced Thingi10K baseline (ten held-out objects, ten configurations, three seeds), the repository includes a converged 1,000-step study (`converged.yaml` across 12 configurations and `converged_multi.yaml` across 210 three-seed runs) evaluating adaptive per-expert Gaussian distance modulation (`D1`, `S2`, `L2`), Cauchy gate controls (`DC`), centroidal medoid geometry-aware sampling (`P1`) and orthogonal random features (`L2`), plus an audited fast-winding-number admission track (`--allow-winding`) for multi-part ShapeNet assemblies. The remaining ShapeNet evaluation requires authorized data access. [Run ledger](results/run_plan.json) · [Measured tables](reports/tables.md) · [Limitations](docs/limitations.md)

![Quality and cost across fields](reports/figures/tradeoffs.png)

## Reproduce the CPU checks

Run in the repository root. Python 3.12.8 on Apple silicon was used for the published measurements. The lock records that environment. The editable install resolves platform-specific dependencies on other systems.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install -e '.[dev]'
moe-sdf doctor
pytest -q
moe-sdf smoke --device cpu
```

The normal install without dev extras supports synthetic shapes. Mesh supervision requires libigl. The smoke command fits a sphere and a box, selects checkpoints by validation error, extracts meshes, verifies the regular models against training medians and summarizes results. Local artifacts live under runs. The open plane is tested analytically. [Test record](results/verification.json)

## Prepare the two datasets

```bash
python scripts/fetch_thingi.py
moe-sdf prepare --dataset thingi10k --data-root data/thingi10k --manifest manifests/thingi10k.json
```

The script uses curl to retrieve the official metadata and fifteen versioned NPZ files. For ShapeNet, obtain authorized [ShapeNetCore v2](https://huggingface.co/datasets/ShapeNet/ShapeNetCore) archives, then extract the five categories listed in the [selection protocol](docs/data_protocol.md).

```bash
python scripts/select_shapenet.py /path/to/ShapeNet
moe-sdf prepare --dataset shapenet --data-root /path/to/ShapeNet --manifest manifests/shapenet.json
moe-sdf train --config configs/experiments/pilot.yaml --dataset shapenet --model regular --shape-id SHAPE_ID --seed 0
```

Replace SHAPE_ID with an admitted ID. The selector refuses to overwrite an already frozen cohort. The input roles are **geometry_as_input** for the source surface and expert anchor context, **supervision_queries** for fitting, and **heldout_queries** for validation and final scoring. MoE models receive additional position and normal information. Scores measure per-object representation.

## Repeat the measured study

```bash
moe-sdf run-matrix --config configs/experiments/development.yaml
moe-sdf run-matrix --config configs/experiments/cost.yaml
moe-sdf run-matrix --config configs/experiments/reduced.yaml
moe-sdf run-matrix --config configs/experiments/timed.yaml
moe-sdf run-matrix --config configs/experiments/ablation.yaml
moe-sdf approximation --checkpoint runs/cost/thingi10k-37322-L1-0/best.pt
moe-sdf benchmark --config configs/experiments/cpu_benchmark.yaml
moe-sdf benchmark --config configs/experiments/large_batch.yaml
moe-sdf summarize --results-root results --output reports
```

The summarizer regenerates CSV and Markdown tables, routing and cost plots, and field examples when local checkpoints are available. The research discussion records the published run. Aggregate JSON is collected from per-run metrics. Use a fresh clone for an independent rerun. Repeated matrix calls skip completed local configurations and resume partial runs. See the [experiment ledger](docs/experiments.md) for timing, sharding and model IDs.

## ShapeNet replication and individual operations

```bash
moe-sdf run-matrix --config configs/experiments/main.yaml --dry-run
moe-sdf run-matrix --config configs/experiments/pilot.yaml --device cuda
moe-sdf run-matrix --config configs/experiments/main.yaml --device cuda
moe-sdf benchmark --config configs/experiments/benchmark.yaml --device cuda
moe-sdf evaluate --checkpoint runs/reduced/thingi10k-37620-L1-0/best.pt --split test
moe-sdf export-mesh --checkpoint runs/reduced/thingi10k-37620-L1-0/best.pt --resolution 256 --output field.ply
```

Use cpu on machines without CUDA. The main configuration runs the ShapeNet counterpart of the completed Thingi10K study. It inherits the same optimizer budget, seeds and model sizes from reduced.yaml. The course names both datasets and leaves the training duration to the project team. The [cost probe](results/cost.json) records eight steps at a larger batch size. A standalone train invocation accepts --resume. The complete training state is in last.pt. Linear models also produce inference.pt, a frozen query module with fixed-size state.

## Code and collaboration

- [Models](src/moe_sdf/models.py) and [attention](src/moe_sdf/attention.py) implement the three field families, distance gate, exact references and export. See the [derivation](docs/method.md).
- [Data](src/moe_sdf/data.py) and [sampling](src/moe_sdf/sampling.py) admit shapes, label queries and choose anchors.
- [Training](src/moe_sdf/training.py), [evaluation](src/moe_sdf/evaluation.py), [benchmarking](src/moe_sdf/benchmark.py) and [reports](src/moe_sdf/report.py) implement the experiment lifecycle.
- [Configuration](configs/default.yaml) defines shared values. Experiment files override them by name. [CLI](src/moe_sdf/cli.py) exposes each operation.

Anyone can fork the public repository, edit a branch and open a pull request. Direct pushes require collaborator access. Keep raw data, credentials, private identifying information, checkpoints and generated meshes out of commits.

