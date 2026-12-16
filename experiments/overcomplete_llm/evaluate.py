"""How much of held-out activations dictionaries explain, and how the model does on the rest.

For each dictionary the activations are replaced by their reconstruction, and the loss of the
model's next-token predictions is measured. The published autoencoder is the TopK one with
32,768 latents and 32 active that OpenAI trained on this layer. It sees each activation with its
own mean taken off and its own scale divided out, two numbers that the others do not get.
"""

import argparse
from collections import defaultdict
from collections.abc import Callable

import torch
from gam_sae import Dictionary
from gpt2 import LAYER, LENGTH, sequences, site
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


Arm = Callable[[torch.Tensor], torch.Tensor]


def published() -> dict[str, Arm]:
    """The autoencoder as published, and its atoms with the codes that ``encode`` finds."""
    weights = load_file(
        hf_hub_download(
            "jbloom/GPT2-Small-OAI-v5-32k-resid-post-SAEs",
            f"v5_32k_layer_{LAYER}.pt/sae_weights.safetensors",
        )
    )
    encoder, decoder, shift, bias = (weights[k] for k in ("W_enc", "W_dec", "b_dec", "b_enc"))
    unit = decoder / decoder.norm(dim=1, keepdim=True)
    atoms = Dictionary(unit.numpy(), shift.numpy(), 1, 32, float("nan"))

    def own(x: torch.Tensor) -> torch.Tensor:
        top = ((x - shift) @ encoder + bias).topk(32)
        codes = torch.zeros(len(x), len(decoder)).scatter(1, top.indices, top.values.relu())
        return codes @ decoder + shift

    def scaled(reconstruct: Arm) -> Arm:
        def apply(x: torch.Tensor) -> torch.Tensor:
            mean, scale = x.mean(1, keepdim=True), x.std(1, keepdim=True)
            return reconstruct((x - mean) / scale) * scale + mean

        return apply

    return {
        "published": scaled(own),
        "published atoms, codes from encode": scaled(
            lambda x: torch.from_numpy(atoms.reconstruct(x.numpy()))
        ),
    }


ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("dictionaries", nargs="*", help=".npz files that fit.py wrote")
ap.add_argument("--sequences", type=int, default=256)
args = ap.parse_args()

arms: dict[str, Arm] = {"the activation itself": lambda x: x}
for path in args.dictionaries:
    sae = Dictionary.load(path)
    arms[path] = lambda x, sae=sae: torch.from_numpy(sae.reconstruct(x.numpy()))
arms |= published()

loss: dict[str, float] = defaultdict(float)
error: dict[str, float] = defaultdict(float)
seen, tokens = [], sequences("test", args.sequences)
with torch.no_grad():
    for batch in tokens.split(16):
        hooked, rows = site(batch)
        x = hooked.acts[rows]
        seen.append(x)
        for name, reconstruct in arms.items():
            y = reconstruct(x)
            error[name] += (x - y).double().square().sum().item()
            logits = hooked.logits(rows, y).reshape(*batch.shape, -1)[:, 1:-1]
            loss[name] += torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), batch[:, 2:].flatten(), reduction="sum"
            ).item()
x = torch.cat(seen).double()
spread = (x - x.mean(0)).square().sum().item()
scored = len(tokens) * (LENGTH - 2)
print(f"{len(x)} held-out rows, {scored} predictions")
clean = loss["the activation itself"] / scored
print(f"loss of the model {clean:.4f}")
print("| Dictionary | Explained variance | Loss rise |\n| --- | --- | --- |")
for name in arms:
    print(f"| {name} | {1 - error[name] / spread:.3f} | {loss[name] / scored - clean:.3f} |")
