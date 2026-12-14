"""Check a portable example offline. Running this file needs only NumPy."""

import argparse
import json
from pathlib import Path

import numpy as np

MODELS = ("B0", "S3", "L3", "L4")


def rows_for(shape_id: str, ledger: Path) -> dict:
    """Return the four seed-zero fits for one design at the larger expert budget."""
    runs = json.loads(ledger.read_text())["runs"]
    selected = [
        r
        for r in runs
        if r["id"] == shape_id
        and r["seed"] == 0
        and r["status"] == "complete"
        and r["split"] == "test"
        and (r["model"] == "B0" or r["config"]["k"] == 512)
    ]
    rows = {r["model"]: r for r in selected}
    if len(selected) != len(MODELS) or set(rows) != set(MODELS):
        raise ValueError("Expected four distinct seed-0 fields in the study")
    return rows


def network(state: dict, prefix: str, x: np.ndarray) -> np.ndarray:
    """Run the affine layers with beta-20 Softplus between them."""
    layer = 0
    while True:
        name = f"{prefix}.{layer}"
        y = x @ state[name + ".weight"].T + state[name + ".bias"]
        layer += 2
        if f"{prefix}.{layer}.weight" not in state:
            return y
        x = np.logaddexp(0, 20 * y) / 20


def predict(state: dict, xyz: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Map normalized (N, 3) points to N signed distances, using bounded batches."""
    xyz = np.asarray(xyz, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or chunk < 1 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite (N, 3) coordinates and a positive chunk size")
    out = np.empty(len(xyz), dtype=np.float32)
    for start in range(0, len(xyz), chunk):
        x = xyz[start : start + chunk]
        target = out[start : start + len(x)]
        if "net.0.weight" in state:
            target[:] = network(state, "net", x).ravel()
            continue
        q = network(state, "query", x)
        key = state["keys"]
        features = [q, x]
        # Exact local scales need a fourth spatial coordinate. Landmarks need three.
        if key.shape[1] == q.shape[1] + 4:
            features.append((x * x).sum(1, keepdims=True))
        logits = np.column_stack(features) @ key.T + state["bias"]
        weights = np.exp(logits - logits.max(1, keepdims=True))
        weights /= weights.sum(1, keepdims=True)
        basis = np.column_stack((network(state, "basis", x), x, np.ones_like(x[:, 0])))
        target[:] = ((weights @ state["values"]) * basis).sum(1)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite distance prediction")
    return out


def verify(path: Path, ledger: Path) -> None:
    """Compare the numerical fields with independently recorded co-located results."""
    with np.load(path, allow_pickle=False) as archive:
        shape_id = str(archive["shape_id"])
        rows = rows_for(shape_id, ledger)
        x, y = archive["x"], archive["y"]
        if x.shape != (20_000, 3) or y.shape != (len(x),) or not np.isfinite(y).all():
            raise ValueError("Expected a complete finite test split")
        print(f"Thingi10K file {shape_id}, seed 0, {len(x):,} held-out points")
        print("Field    Bytes     Test MAE       RMSE     MAE gap")
        for mid in MODELS:
            state = {
                k[len(mid) + 1 :]: archive[k]
                for k in archive.files
                if k.startswith(mid + "/")
            }
            size = sum(a.nbytes for a in state.values())
            err = predict(state, x) - y
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err**2)))
            expected = rows[mid]
            gap = abs(mae - expected["mae"])
            print(f"{mid:<5} {size:8d}    {mae:.7f}  {rmse:.7f}   {gap:.1e}")
            if max(gap, abs(rmse - expected["rmse"])) > 1e-6:
                raise ValueError(f"{mid} differs from the study by more than 1e-6")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", type=Path)
    parser.add_argument("--ledger", type=Path, default=Path("results/centers.json"))
    args = parser.parse_args()
    verify(args.example, args.ledger)
