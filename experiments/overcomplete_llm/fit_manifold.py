"""Fit curves to harvested activations and say how much of held-out rows they explain.

`--acts-dir` is what `harvest_residual_stream.py` wrote. The fit runs on the CPU, in the
leading principal components of the training rows, because its memory grows with the square of
`atoms * columns`: 64 circles on 32 columns need about 1 GB, 128 on 64 columns about 15 GB.
The saved basis turns a point of an atom back into an activation:
`mean + basis @ model.steer(...)`.
"""

import argparse
import json
import logging
import time
from pathlib import Path

import gam_sae
import numpy as np


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--acts-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=4000)
    ap.add_argument("--columns", type=int, default=16)
    ap.add_argument("--atoms", type=int, default=24)
    ap.add_argument("--active", type=int, default=2)
    ap.add_argument("--shape", default="circle")
    ap.add_argument("--dim", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def spread(path: Path, rows: int) -> np.ndarray:
    """`rows` rows taken evenly from the file, so that they come from many documents."""
    stored = np.load(path, mmap_mode="r")
    index = np.linspace(0, len(stored) - 1, min(rows, len(stored))).astype(int)
    return np.asarray(stored[index], dtype=np.float64)


def explained(x: np.ndarray, fitted: np.ndarray, mean: np.ndarray) -> float:
    return float(1 - np.square(x - fitted).sum() / np.square(x - mean).sum())


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train = spread(args.acts_dir / "train.npy", args.rows)
    held_out = spread(args.acts_dir / "eval.npy", args.rows)

    mean = train.mean(0)
    _, _, directions = np.linalg.svd(train - mean, full_matrices=False)
    basis = directions[: args.columns].T
    # One unit for every column, so that the numbers do not depend on the model's scale.
    unit = float(np.sqrt(np.square((train - mean) @ basis).mean()))
    np.savez(args.out_dir / "basis.npz", mean=mean, basis=basis * unit)
    x, y = (train - mean) @ basis / unit, (held_out - mean) @ basis / unit

    start = time.time()
    model = gam_sae.fit_manifold(
        x, args.atoms, active=args.active, shape=args.shape, dim=args.dim, seed=args.seed
    )
    seconds = time.time() - start
    model.save(args.out_dir / "model.json")

    numbers = args.active * model.codes[1].shape[2]
    line = x @ np.linalg.svd(x, full_matrices=False)[2][:numbers].T
    report = {
        "model": {name: str(value) for name, value in vars(args).items()},
        "seconds": round(seconds, 1),
        "atoms_kept": model.n_atoms,
        "explained_variance": model.explained_variance,
        "explained_variance_held_out": explained(y, model.reconstruct(y), x.mean(0)),
        "explained_variance_of_as_many_principal_components": float(
            np.square(line).sum() / np.square(x).sum()
        ),
        "share_of_the_variance_in_these_columns": float(
            np.square(x * unit).sum() / np.square(train - mean).sum()
        ),
        "certificate": json.loads(model.certificate),
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
