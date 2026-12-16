"""Fit one dictionary to activations of GPT-2 small and save it."""

import argparse
import time

import gam_sae
from gpt2 import activations, sequences

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("out", help="the .npz file to write")
ap.add_argument("--atoms", type=int, default=32768)
ap.add_argument("--block-size", type=int, default=2)
ap.add_argument("--active", type=int, default=32)
ap.add_argument("--sequences", type=int, default=2400)
ap.add_argument("--tolerance", type=float, default=1e-3)
args = ap.parse_args()

rows = activations(sequences("train", args.sequences)).numpy()
start = time.time()
sae = gam_sae.fit_dictionary(
    rows,
    args.atoms,
    active=args.active,
    block_size=args.block_size,
    tolerance=args.tolerance,
)
sae.save(args.out)
print(
    f"{args.out}: {len(rows)} rows, explained variance {sae.explained_variance:.4f}, "
    f"{time.time() - start:.0f} s"
)
