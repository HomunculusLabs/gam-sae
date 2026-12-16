"""GPT-2 small, Wikipedia articles, and the activations after its eighth layer."""

import re

import torch
from datasets import load_dataset
from gam_sae.torch import HookSite
from transformers import AutoModelForCausalLM, AutoTokenizer

LAYER, LENGTH = 7, 128
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()


def sequences(split: str, count: int) -> torch.Tensor:
    """``count`` sequences of tokens, at most eight from one article, spread over ``split``."""
    text = "".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)["text"])
    articles = re.split(r"^ = [^=\n]+ = \n", text, flags=re.MULTILINE)[1:]
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    found: list[torch.Tensor] = []
    for article in articles[:: max(1, 4 * len(articles) // count)]:
        tokens = tokenizer(article, return_tensors="pt").input_ids[0]
        whole = min(8, len(tokens) // LENGTH)
        found += tokens[: whole * LENGTH].reshape(whole, LENGTH)
    if len(found) < count:
        raise ValueError(f"{split} gives {len(found)} sequences of the {count} asked for")
    return torch.stack(found[:count])


def site(tokens: torch.Tensor) -> tuple[HookSite, torch.Tensor]:
    """The activations of a batch of sequences, and the rows to use.

    The first position of a sequence has an activation unlike all others and is left out.
    """
    hooked = HookSite(model, model.transformer.h[LAYER], tokens)
    return hooked, torch.arange(tokens.numel())[torch.arange(tokens.numel()) % LENGTH > 0]


def activations(tokens: torch.Tensor) -> torch.Tensor:
    batches = (site(batch) for batch in tokens.split(64))
    return torch.cat([hooked.acts[rows] for hooked, rows in batches])
