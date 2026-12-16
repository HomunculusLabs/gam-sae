"""Which features of a small language model are more than a direction? Minutes on a CPU.

GPT-2 reads Wikipedia articles. A dictionary of planes explains the activations after its
seventh layer, and `shape_of` tells what the codes of each plane trace. The same steps on
Gaussian noise of the same covariance show how many shapes come up by chance.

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

SEQUENCES, LENGTH = 2048, 128
ATOMS, ACTIVE = 2048, 16
MIN_ROWS = 300  # A shape needs a few hundred points to stand out from noise.
RATE = 0.01

start = time.time()


def say(text):
    print(f"[{time.time() - start:4.0f} s] {text}", flush=True)


tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
text = "".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
tokens = tokenizer(text[: 8 * SEQUENCES * LENGTH], return_tensors="pt").input_ids[0]
tokens = tokens[: SEQUENCES * LENGTH].reshape(SEQUENCES, LENGTH)
say(f"{tokens.numel()} tokens")

acts = torch.cat([HookSite(model, model.transformer.h[6], batch).acts for batch in tokens.split(64)])
# The first position of a sequence has an activation unlike all others.
inside = (torch.arange(tokens.numel()) % LENGTH) > 0
acts, words = acts[inside].numpy(), tokens.flatten()[inside].numpy()
say(f"activations {acts.shape}")


def planes_with_shapes(rows):
    """Fit a dictionary of planes and name the shape of every plane that enough rows use."""
    sae = gam_sae.fit_dictionary(rows, ATOMS, active=ACTIVE)
    say(f"explained variance {sae.explained_variance:.3f}")
    codes = sae.encode(rows)
    used = np.bincount(codes.blocks[codes.values.any(-1)], minlength=ATOMS // 2)
    shapes = {
        int(block): gam_sae.shape_of(sae.points(rows, codes, block), false_positive_rate=RATE)
        for block in np.flatnonzero(used >= MIN_ROWS)
    }
    say(f"{len(shapes)} planes judged: {dict(Counter(s.name for s in shapes.values()))}")
    return codes, shapes


rng = np.random.default_rng(0)
noise = rng.normal(size=acts.shape) @ np.linalg.cholesky(np.cov(acts.T)).T + acts.mean(0)
say("noise of the same covariance")
planes_with_shapes(noise.astype(np.float32))

say("activations")
codes, shapes = planes_with_shapes(acts)
for name in ("ring", "clusters", "line", "ray"):
    ranked = sorted((b for b in shapes if shapes[b].name == name), key=lambda b: -shapes[b].gain)
    for block in ranked[:12]:
        row, slot = np.nonzero(codes.blocks == block)
        point = codes.values[row, slot]
        sector = np.floor((np.arctan2(point[:, 1], point[:, 0]) / (2 * np.pi) + 0.5) * 8) % 8
        around = [
            "/".join(repr(tokenizer.decode(int(w)))[1:-1] for w, _ in Counter(words[row[sector == s]]).most_common(3))
            for s in range(8)
        ]
        say(f"plane {block}: {shapes[block]}\n         " + " | ".join(around))
