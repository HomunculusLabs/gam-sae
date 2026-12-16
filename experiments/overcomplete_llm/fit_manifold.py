"""Fit curves to activations and say which rows lie where on them, and how surely.

`--acts` is a `.npy` file of rows by columns. With `--tokens`, a file with the token of each row,
and `--keep`, only the rows of those tokens are fitted. The fit does not see the tokens.

The fit runs on the CPU, in the leading principal components of the rows. Its memory grows with
the square of `atoms * columns`: 64 circles on 32 columns need about 1 GB, 128 on 64 columns about
15 GB. The saved basis turns a point of an atom back into an activation:
`mean + basis @ model.steer(...)`.

`--out-dir` is made, and receives `report.json`, `model.json`, `basis.npz` and `rows.npz`. The
last is a table with one line for each atom that a row uses: `row` in the file, `token`, `atom`,
`coordinate` and `error`, its standard error relative to the atom's other rows. If the fit does not
settle, there is only the report, which says why, and the command fails.

`--noise` replaces the rows by Gaussian noise with their mean and covariance, which has no
tokens. A shape that is found there too says nothing about the activations.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import gam_sae
import numpy as np


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--acts", type=Path, required=True)
    ap.add_argument("--held-out", type=Path, help="rows to reconstruct after the fit")
    ap.add_argument("--tokens", type=Path)
    ap.add_argument("--keep", type=int, nargs="+", help="tokens whose rows are fitted")
    ap.add_argument("--noise", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=4000)
    ap.add_argument("--columns", type=int, default=16)
    ap.add_argument("--atoms", type=int, default=24)
    ap.add_argument("--active", type=int, default=2)
    ap.add_argument("--shape", default="circle")
    ap.add_argument("--dim", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if (args.tokens is None) != (args.keep is None):
        ap.error("--tokens and --keep need each other")
    return args


def spread(count: int, most: int) -> np.ndarray:
    """At most `most` of `count` places, taken evenly, so that they come from many documents."""
    return np.linspace(0, count - 1, min(most, count)).astype(int)


def noise_like(x: np.ndarray, seed: int) -> np.ndarray:
    """As many Gaussian rows, whose distribution has the mean and the covariance of `x`."""
    mean = x.mean(0)
    mix = np.random.default_rng(seed).standard_normal((len(x), len(x)))
    return mean + mix @ (x - mean) / np.sqrt(len(x))


def explained(x: np.ndarray, fitted: np.ndarray, mean: np.ndarray) -> float:
    return float(1 - np.square(x - fitted).sum() / np.square(x - mean).sum())


def table(model: gam_sae.ManifoldSAE, rows: np.ndarray, tokens: np.ndarray | None) -> dict:
    """One line for each atom that a row uses."""
    atoms, coordinates = model.codes
    row, slot = np.nonzero(atoms < model.n_atoms)
    columns = {
        "row": rows[row],
        "atom": atoms[row, slot],
        "coordinate": coordinates[row, slot],
        "error": model.coordinate_errors[row, slot],
    }
    if tokens is not None:
        columns["token"] = tokens[row]
    return columns


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    # A new folder, or a refusal could lie next to the atoms of an earlier fit.
    args.out_dir.mkdir(parents=True)
    stored = np.load(args.acts, mmap_mode="r")
    rows, tokens = np.arange(len(stored)), None
    if args.tokens is not None:
        tokens = np.load(args.tokens).ravel()
        if len(tokens) != len(stored):
            sys.exit(f"{len(stored)} rows, but {len(tokens)} tokens")
        rows = np.flatnonzero(np.isin(tokens, args.keep))
    if len(rows) == 0:
        sys.exit("no row to fit")
    rows = rows[spread(len(rows), args.rows)]
    train = np.asarray(stored[rows], dtype=np.float64)
    if tokens is not None:
        tokens = tokens[rows]
    if args.noise:
        train, rows, tokens = noise_like(train, args.seed), np.arange(len(rows)), None

    mean = train.mean(0)
    _, _, directions = np.linalg.svd(train - mean, full_matrices=False)
    basis = directions[: args.columns].T
    # One unit for every column, so that the numbers do not depend on the model's scale.
    unit = float(np.sqrt(np.square((train - mean) @ basis).mean()))
    x = (train - mean) @ basis / unit
    report = {
        "arguments": {name: str(value) for name, value in vars(args).items()},
        "rows": len(x),
        "share_of_the_variance_in_these_columns": float(
            np.square(x * unit).sum() / np.square(train - mean).sum()
        ),
    }

    def write() -> None:
        (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))

    start = time.time()
    try:
        model = gam_sae.fit_manifold(
            x, args.atoms, active=args.active, shape=args.shape, dim=args.dim, seed=args.seed
        )
    except gam_sae.ConvergenceError as error:
        report["refused"] = str(error)
        write()
        sys.exit("the fit did not settle, so there are no atoms to report")
    report["seconds"] = round(time.time() - start, 1)
    model.save(args.out_dir / "model.json")
    np.savez(args.out_dir / "basis.npz", mean=mean, basis=basis * unit)
    lines = table(model, rows, tokens)
    np.savez(args.out_dir / "rows.npz", **lines)

    used = [lines["atom"] == atom for atom in range(model.n_atoms)]
    numbers = args.active * model.codes[1].shape[2]
    line = x @ np.linalg.svd(x, full_matrices=False)[2][:numbers].T
    report |= {
        "atoms": [
            {
                "shape": shape,
                "rows": int(own.sum()),
                "median_error": float(np.median(lines["error"][own])),
            }
            for shape, own in zip(model.shapes, used, strict=True)
        ],
        "noise_level": float(model.noise_level * unit),
        "criterion": model.criterion,
        "explained_variance": model.explained_variance,
        "explained_variance_of_as_many_principal_components": float(
            np.square(line).sum() / np.square(x).sum()
        ),
        "certificate": json.loads(model.certificate),
    }
    if args.held_out is not None:
        held_out = np.load(args.held_out, mmap_mode="r")
        held_out = np.asarray(held_out[spread(len(held_out), args.rows)], dtype=np.float64)
        y = (held_out - mean) @ basis / unit
        report["explained_variance_held_out"] = explained(y, model.reconstruct(y), x.mean(0))
    write()


if __name__ == "__main__":
    main()
