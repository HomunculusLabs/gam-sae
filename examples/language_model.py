"""Which features of a small language model are more than a direction? Minutes on a CPU.

GPT-2 reads Wikipedia articles. A dictionary of planes explains the activations after its
seventh layer, and `shapes` tells what the codes of each plane trace. Gaussian noise of the
same mean and covariance, coded with the same planes, shows how many shapes come up by
chance.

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

# 1,024 planes, at most 8 of them for one token.
sae = gam_sae.fit_dictionary(acts, 2048, active=16, tolerance=1e-3)
say(f"explained variance {sae.explained_variance:.3f}")

rng = np.random.default_rng(0)
noise = rng.normal(size=acts.shape) @ np.linalg.cholesky(np.cov(acts.T)).T + acts.mean(0)
for what, rows in (("noise", noise.astype(np.float32)), ("activations", acts)):
    shapes = sae.shapes(rows)
    say(f"{what}: {len(shapes)} planes, {dict(Counter(s.name for s in shapes.values()))}")

codes = sae.encode(acts)
for name in ("ring", "clusters", "line", "ray"):
    planes = [plane for plane in shapes if shapes[plane].name == name]
    for plane in sorted(planes, key=lambda plane: -shapes[plane].gain)[:5]:
        row, slot = np.nonzero(codes.blocks == plane)
        point = codes.values[row, slot]
        # The most frequent tokens in each eighth of the turn.
        eighth = ((np.arctan2(point[:, 1], point[:, 0]) / (2 * np.pi)) * 8).astype(int) % 8
        around = [
            "/".join(tokenizer.decode(w).strip() for w, _ in Counter(words[row[eighth == e]]).most_common(3))
            for e in range(8)
        ]
        print(f"plane {plane}: {shapes[plane]}\n    " + " | ".join(around))
