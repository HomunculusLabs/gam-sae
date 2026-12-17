"""What a dictionary of planes finds in a small language model, and a circle that it misses.

GPT-2 reads Wikipedia articles, and a dictionary explains the activations after its seventh
layer. `shapes` tells what the codes of each plane trace. Gaussian noise with the same mean
and covariance goes through the same planes, to show how many shapes come up by chance.

The names of the months lie on a circle, in the order of the calendar. That can be seen with
the labels in hand. The dictionary, which has no labels, does not find it.

Needs `pip install transformers datasets` besides `gam-sae[torch]`.
"""

import time
from collections import Counter

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import gam_sae
from gam_sae.torch import HookSite

SEQUENCES, LENGTH, EACH_MONTH = 512, 128, 60
MONTHS = (
    "January February March April May June July August September October November December"
).split()
start = time.time()


def say(text):
    print(f"[{time.time() - start:4.0f} s] {text}", flush=True)


tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
text = "".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
stream = tokenizer(text, return_tensors="pt").input_ids[0]


def read(tokens):
    """The activations of each token of some sequences: `(sequences, positions, columns)`."""
    sites = (HookSite(model, model.transformer.h[6], part) for part in tokens.split(64))
    return torch.cat([site.acts for site in sites]).reshape(*tokens.shape, -1)


# The first position of a sequence has an activation unlike all others.
tokens = stream[: SEQUENCES * LENGTH].reshape(SEQUENCES, LENGTH)
acts, words = read(tokens)[:, 1:].flatten(0, 1).numpy(), tokens[:, 1:].flatten()
say(f"{len(acts)} activations of {acts.shape[1]} numbers")

# 512 planes, at most four of them for one token.
sae = gam_sae.fit_dictionary(acts, 1024, active=8, tolerance=1e-3)
say(f"explained variance {sae.explained_variance:.2f}")

rng = np.random.default_rng(0)
noise = rng.normal(size=acts.shape) @ np.linalg.cholesky(np.cov(acts.T)).T + acts.mean(0)
for what, rows in (("noise", noise), ("the activations", acts)):
    shapes = sae.shapes(rows)
    named = Counter(shape.name for shape in shapes.values() if shape.name != "none")
    say(f"{named.total()} of {len(shapes)} planes have a shape on {what}: {dict(named)}")

# For each kind of shape the plane that shows it best, with the words that reach furthest along
# each of its four half-axes.
codes = sae.encode(acts)
for kind in named:
    plane = max((p for p in shapes if shapes[p].name == kind), key=lambda p: shapes[p].gain)
    print(f"plane {plane}: {shapes[plane]}")
    row, slot = np.nonzero(codes.blocks == plane)
    point = codes.values[row, slot]
    for name, reach in zip(("right", "up", "left", "down"), (*point.T, *-point.T)):
        far = [tokenizer.decode(words[row[at]]).strip() for at in np.argsort(-reach)[:20]]
        print(f"    {name:5s}", " / ".join(dict.fromkeys(far)))

# Sixty places from all over the text for each month, each read with the 63 tokens before it.
places = []
for month in MONTHS:
    at = torch.nonzero(stream[63:] == tokenizer.encode(" " + month)[0]).flatten()
    places.append(at[torch.linspace(0, len(at) - 1, EACH_MONTH).long()])
months = read(stream.unfold(0, 64, 1)[torch.cat(places)])[:, -1].numpy()


def turns(points):
    """The direction of each month's mean in a plane, in degrees from January."""
    x, y = points.reshape(len(MONTHS), EACH_MONTH, 2).mean(1).T
    turn = np.degrees(np.unwrap(np.arctan2(y, x)))
    return dict(zip(MONTHS, (turn - turn[0]).round().astype(int).tolist()))


# With the labels: the plane in which the means of the twelve months differ most.
means = months.reshape(len(MONTHS), EACH_MONTH, -1).mean(1)
axes = np.linalg.svd(means - means.mean(0), full_matrices=False)[2][:2]
say(f"the months in their own plane: {turns((months - means.mean(0)) @ axes.T)}")

# Without: the plane of the dictionary that serves most of them.
codes = sae.encode(months)
used = codes.values.any(-1)
(plane, count), *_ = Counter(codes.blocks[used].tolist()).most_common(1)
served = np.where((codes.blocks == plane)[..., None], codes.values, 0).sum(1)
print(f"plane {plane} serves {count} of {len(months)}, in these directions: {turns(served)}")
