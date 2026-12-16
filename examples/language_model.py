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

SEQUENCES, LENGTH = 512, 128
MONTHS = (
    "January February March April May June July August September October November December"
).split()
start = time.time()


def say(text):
    print(f"[{time.time() - start:4.0f} s] {text}", flush=True)


tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
text = "".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
tokens = tokenizer(text[: 8 * SEQUENCES * LENGTH], return_tensors="pt").input_ids[0]
tokens = tokens[: SEQUENCES * LENGTH].reshape(SEQUENCES, LENGTH)
acts = torch.cat([HookSite(model, model.transformer.h[6], part).acts for part in tokens.split(64)])
# The first position of a sequence has an activation unlike all others.
inside = (torch.arange(tokens.numel()) % LENGTH) > 0
acts, words = acts[inside].numpy(), tokens.flatten()[inside].numpy()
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

codes = sae.encode(acts)
clearest = sorted((p for p in shapes if shapes[p].name != "none"), key=lambda p: -shapes[p].gain)
for plane in clearest[:8]:
    row, slot = np.nonzero(codes.blocks == plane)
    point = codes.values[row, slot]
    print(f"plane {plane}: {shapes[plane]}")
    # The words that reach furthest along each of the four half-axes.
    for name, reach in zip(("right", "up", "left", "down"), (*point.T, *-point.T)):
        far = [tokenizer.decode(int(words[row[at]])).strip() for at in np.argsort(-reach)[:20]]
        print(f"    {name:5s}", " / ".join(dict.fromkeys(far)))

# The mean activation of each month, seen in the plane in which these twelve differ most.
ids = [tokenizer.encode(" " + month)[0] for month in MONTHS]
means = np.stack([acts[words == i].mean(0) for i in ids])
means -= means.mean(0)
x, y = np.linalg.svd(means, full_matrices=False)[2][:2] @ means.T
turn = np.degrees(np.unwrap(np.arctan2(y, x)))
say(f"degrees from January, with the labels: {dict(zip(MONTHS, (turn - turn[0]).round().tolist()))}")

row, slot = np.nonzero(np.isin(words, ids)[:, None] & codes.values.any(-1))
(plane, used), *_ = Counter(codes.blocks[row, slot].tolist()).most_common(1)
here = codes.blocks[row, slot] == plane
row, point = row[here], codes.values[row, slot][here]
turn = {
    month: np.degrees(np.arctan2(*point[words[row] == i].mean(0)[::-1])).round().tolist()
    for month, i in zip(MONTHS, ids)
    if (words[row] == i).any()
}
print(f"plane {plane} serves {used} of {np.isin(words, ids).sum()} months, in these directions: {turn}")
