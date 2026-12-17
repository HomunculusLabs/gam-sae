"""The block dictionary against a TopK autoencoder, on the same rows.

    python bench/topk_baseline.py                 every data set below
    python bench/topk_baseline.py planes nothing  only these
    python bench/topk_baseline.py --train A.npy --eval B.npy --atoms 2048 --active 16

The autoencoder is the published recipe (Gao et al. 2024, arXiv:2406.04093), trained with
Adam: the largest pre-activations kept, unit decoder rows, and an auxiliary loss that lets
latents which no longer fire explain what is left. It is trained with several learning
rates, then for twice as many steps with the best rate and the next lower one, and so on
until twice as many steps explain hardly more. The run that explains held-out rows best
counts, which can only flatter it.

Both methods get the same rows, the same number of atoms and the same number of active
atoms in a row. Each run has a process and all its processors to itself. The best
autoencoder and the dictionary run twice, in the order dictionary, autoencoder,
autoencoder, dictionary, so that a machine that slows down shows. Limit the processors
with `taskset`. Needs torch, and uses a GPU for the autoencoder if there is one.
"""

import argparse
import json
import logging
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

HELD_OUT = 4096
BATCH = 1024
STEPS = 4_000
RATES = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
# Twice as many steps have to explain at least this much more of the held-out rows.
WORTH = 0.002


class Data(NamedTuple):
    train: np.ndarray
    held_out: np.ndarray
    atoms: int
    active: int
    block_size: int = 1
    truth: np.ndarray | None = None


def planted(rows: int, width: int, atoms: int, active: int, block_size: int) -> Data:
    """Rows that add up `active` atoms, in blocks, and noise of 0.04 in every column.

    The blocks have random directions, and the first ones are used far more often than the
    last. A single atom has a positive coefficient, as an autoencoder needs it. A block of
    two holds a circle: the row's point on it has a random angle.
    """
    rng = np.random.default_rng(0)
    blocks, slots, n = atoms // block_size, active // block_size, rows + HELD_OUT
    frames = np.linalg.qr(rng.standard_normal((blocks, width, block_size)))[0]
    frames = frames.transpose(0, 2, 1)
    x = 0.04 * rng.standard_normal((n, width))
    for _ in range(slots):
        block = (blocks * rng.random(n) ** 2).astype(int)
        size = 0.3 + 2 * rng.random(n) * rng.random(n)
        point = rng.standard_normal((n, block_size))
        point = point / np.linalg.norm(point, axis=1, keepdims=True) if block_size > 1 else 1.0
        x += np.einsum("nb,nbw->nw", size[:, None] * point, frames[block])
    x = x.astype(np.float32)
    truth = frames.reshape(atoms, width).astype(np.float32)
    return Data(x[:rows], x[rows:], atoms, active, block_size, truth)


def nothing(rows: int, width: int, atoms: int, active: int) -> Data:
    """Rows in random directions: there is no dictionary to find."""
    x = np.random.default_rng(0).standard_normal((rows + HELD_OUT, width)).astype(np.float32)
    return Data(x[:rows], x[rows:], atoms, active)


DATA = {
    "few": lambda: planted(8_192, 32, atoms=48, active=3, block_size=1),
    "single": lambda: planted(32_768, 256, atoms=2_048, active=16, block_size=1),
    "planes": lambda: planted(32_768, 256, atoms=2_048, active=16, block_size=2),
    "nothing": lambda: nothing(32_768, 256, atoms=2_048, active=16),
}


def load(args: argparse.Namespace) -> Data:
    if args.train is None:
        return DATA[args.data[0]]()
    rows = [np.load(path, mmap_mode="r").astype(np.float32) for path in (args.train, args.eval)]
    return Data(rows[0], rows[1], args.atoms, args.active, args.block_size)


def explained(x: np.ndarray, fitted: np.ndarray) -> float:
    x = x.astype(np.float64)
    return float(1 - np.square(x - fitted).sum() / np.square(x - x.mean(0)).sum())


def dictionary(data: Data, block_size: int) -> dict:
    import gam_sae

    passes = []

    class Passes(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            text = record.getMessage()
            if text.startswith("pass "):
                passes.append(int(text.split()[1].rstrip(":")))

    logging.basicConfig(level=logging.INFO, handlers=[Passes()])
    start = time.perf_counter()
    model = gam_sae.fit_dictionary(
        data.train, data.atoms, active=data.active, block_size=block_size
    )
    seconds = time.perf_counter() - start
    codes = model.encode(data.train)
    used = np.unique(codes.blocks[np.abs(codes.values).max(2) > 0])
    held_out = explained(data.held_out, model.reconstruct(data.held_out))
    return {
        "passes": max(passes),
        "seconds": seconds,
        "train": explained(data.train, model.decode(codes)),
        "held_out": held_out,
        "least_squares": held_out,
        "pursuit": held_out,
        "dead": data.atoms - block_size * len(used),
    }


def autoencoder(data: Data, steps: int, rate: float, out: Path | None) -> dict:
    import gam_sae
    import torch

    torch.set_num_threads(len(os.sched_getaffinity(0)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    mean = data.train.mean(0, dtype=np.float64).astype(np.float32)
    # The rates are for rows of about unit length.
    scale = float(np.sqrt(np.square(data.train - mean).sum(1).mean()))
    x = torch.from_numpy((data.train - mean) / scale).to(device)
    width, epoch = x.shape[1], math.ceil(len(x) / BATCH)
    start = time.perf_counter()

    decoder = torch.nn.functional.normalize(torch.randn(data.atoms, width, device=device), dim=1)
    encoder = decoder.T.clone()
    before, bias = torch.zeros(width, device=device), torch.zeros(data.atoms, device=device)
    weights = [w.requires_grad_() for w in (encoder, decoder, before, bias)]
    adam = torch.optim.Adam(weights, lr=rate)

    def encode(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = (rows - before) @ encoder + bias
        values, places = raw.topk(data.active, dim=1)
        return raw, torch.relu(values), places

    fired = torch.zeros(data.atoms, dtype=torch.long, device=device)
    for step in range(steps):
        if step % epoch == 0:
            order = torch.randperm(len(x), device=device)
        rows = x[order[step % epoch * BATCH :][:BATCH]]
        raw, values, places = encode(rows)
        left = rows - before - torch.zeros_like(raw).scatter(1, places, values) @ decoder
        loss = left.square().sum() / rows.square().sum()
        fired[places[values > 0]] = step
        dead = step - fired >= epoch
        if dead.any():
            count = min(width // 2, int(dead.sum()))
            values, places = raw.masked_fill(~dead, -torch.inf).topk(count, dim=1)
            extra = torch.zeros_like(raw).scatter(1, places, torch.relu(values)) @ decoder
            target = left.detach()
            loss = loss + (target - extra).square().sum() / target.square().sum() / 32
        adam.zero_grad()
        loss.backward()
        with torch.no_grad():
            decoder.grad -= (decoder.grad * decoder).sum(1, keepdim=True) * decoder
            # The rate falls to zero over the last fifth.
            adam.param_groups[0]["lr"] = rate * min(1.0, 5 * (1 - step / steps))
            adam.step()
            decoder /= decoder.norm(dim=1, keepdim=True)
    seconds = time.perf_counter() - start

    @torch.no_grad()
    def rebuild(rows: np.ndarray, least_squares: bool) -> tuple[np.ndarray, torch.Tensor]:
        parts, used = [], torch.zeros(data.atoms, dtype=torch.bool, device=device)
        for part in torch.from_numpy((rows - mean) / scale).to(device).split(BATCH):
            _, values, places = encode(part)
            used[places[values > 0]] = True
            chosen = decoder[places]
            if least_squares:
                target = (part - before).unsqueeze(2)
                values = torch.linalg.lstsq(chosen.transpose(1, 2), target).solution.squeeze(2)
            fitted = torch.einsum("nk,nkw->nw", values, chosen) + before
            parts.append((scale * fitted).cpu())
        return torch.cat(parts).numpy(), used

    train, used = rebuild(data.train, False)
    held_out, _ = rebuild(data.held_out, False)
    solved, _ = rebuild(data.held_out, True)
    atoms = decoder.detach().cpu().numpy()
    centre = mean + scale * before.detach().cpu().numpy()
    pursuit = gam_sae.Dictionary(atoms, centre, 1, data.active, math.nan)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        held_out.tofile(out / "eval_recon.f32")
        mean.tofile(out / "train_mean.f32")
    return {
        "steps": steps,
        "rate": rate,
        "passes": steps // epoch,
        "seconds": seconds,
        "train": explained(data.train, train + mean),
        "held_out": explained(data.held_out, held_out + mean),
        "least_squares": explained(data.held_out, solved + mean),
        "pursuit": explained(data.held_out, pursuit.reconstruct(data.held_out)),
        "dead": data.atoms - int(used.sum()),
    }


def ceiling(data: Data) -> float:
    """What the planted blocks explain of the held-out rows, coded like the dictionary's."""
    import gam_sae

    mean = np.zeros(data.truth.shape[1], np.float32)
    truth = gam_sae.Dictionary(data.truth, mean, data.block_size, data.active, math.nan)
    return explained(data.held_out, truth.reconstruct(data.held_out))


def compare(name: str, options: list[str], blocks: list[int]) -> None:
    def run(*job: object) -> dict:
        command = [sys.executable, __file__, *options, "--job", json.dumps(job)]
        result = json.loads(subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout)
        print(name, *job, json.dumps(result), file=sys.stderr, flush=True)
        return result

    data_line = run("describe")
    first = [run("dictionary", block) for block in blocks]
    steps, rates, best = STEPS, RATES, None
    while True:
        longer = max(
            (run("autoencoder", steps, rate) for rate in rates), key=lambda r: r["held_out"]
        )
        levels = best is not None and longer["held_out"] - best["held_out"] < WORTH
        if best is None or longer["held_out"] > best["held_out"]:
            best = longer
        if levels:
            break
        steps, at = 2 * steps, RATES.index(best["rate"])
        rates = RATES[max(at - 1, 0) : at + 1]
    again = run("autoencoder", best["steps"], best["rate"])
    second = [run("dictionary", block) for block in reversed(blocks)][::-1]

    lines = [
        (f"dictionary, blocks of {block}", one, two)
        for block, one, two in zip(blocks, first, second, strict=True)
    ]
    lines.append((f"autoencoder, {best['steps']} steps at {best['rate']:g}", best, again))
    shares = {
        "train": "Training rows",
        "held_out": "Held-out rows",
        "least_squares": "Same atoms in each row, best codes",
        "pursuit": "Atoms chosen by pursuit",
    }
    print(f"\n{name}: {data_line}\n")
    print("| | Passes | Seconds |", " | ".join(shares.values()), "| Dead atoms |")
    print("| --- " * (len(shares) + 4) + "|")
    for label, one, two in lines:
        numbers = " | ".join(f"{one[share]:.4f}" for share in shares)
        seconds = f"{one['seconds']:.0f}, {two['seconds']:.0f}"
        print(f"| {label} | {one['passes']} | {seconds} | {numbers} | {one['dead']} |")
    if name in DATA and name != "nothing":
        print(f"\nThe planted atoms themselves explain {run('ceiling'):.4f} of the held-out rows.")
    sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", nargs="*", help=f"of {', '.join(DATA)}; all without --train")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--eval", type=Path)
    parser.add_argument("--atoms", type=int)
    parser.add_argument("--active", type=int)
    parser.add_argument("--block-size", type=int, default=2)
    parser.add_argument("--out", type=Path, help="keep the autoencoder's held-out rows here")
    parser.add_argument("--job", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.job is not None:
        data, (method, *settings) = load(args), json.loads(args.job)
        if method == "dictionary":
            result = dictionary(data, *settings)
        elif method == "autoencoder":
            result = autoencoder(data, *settings, args.out)
        elif method == "ceiling":
            result = ceiling(data)
        else:
            rows, width = data.train.shape
            result = (
                f"{rows} rows, {len(data.held_out)} held out, {width} columns, "
                f"{data.atoms} atoms, {data.active} in a row"
            )
        print(json.dumps(result))
    elif args.train is not None:
        compare(args.train.stem, sys.argv[1:], sorted({1, args.block_size}))
    else:
        for name in args.data or DATA:
            compare(name, [name], [1, 2] if name == "planes" else [1])


if __name__ == "__main__":
    main()
