# gam-sae

Sparse dictionaries and manifold atoms for the activations of a neural network,
fitted by the [gam](https://github.com/SauersML/gam) engine in Rust, with a small
Python package on top.

A sparse autoencoder explains an activation by a few directions. Some features are not
directions: the days of the week lie on a circle, and a dictionary of directions cuts
that circle into pieces. This repository has two fits that keep such a feature whole.

| Fit | An activation is | Use it for |
| --- | --- | --- |
| `fit_dictionary` | a sum of a few blocks, each a small subspace with free coordinates | many features on many tokens; blocks of one atom are the usual TopK dictionary |
| `fit_manifold` | a sum of points on a few curves or surfaces: circles, spheres, tori, lines, patches | reading the coordinate of a feature and moving along it |

A fit is returned only when it met its stopping rule. Otherwise it raises
`gam_sae.ConvergenceError`.

Start with `fit_dictionary`. `fit_manifold` needs more atoms than the activations have
columns, and it is slow. On circles that share a small space it can run for an hour and
fail, or stop at a poor fit, so check `explained_variance`.

## Example

[`examples/quickstart.py`](examples/quickstart.py) runs in under a second on a CPU. It
plants six circles in eight dimensions, finds them, and turns one point by three hours:

```python
sae = gam_sae.fit_dictionary(activations, 12, active=2)  # blocks of two atoms
codes = sae.encode(activations)
turned = codes.values[row] @ rotation
moved = activations[row] + sae.decode(gam_sae.Codes(codes.blocks[row], turned)) - sae.reconstruct(activations[row])
```

`sae.shapes(activations)` names what the codes of each block of two trace: a ring, a line, a
ray, clusters, or nothing. On Gaussian noise about 1% of the blocks get a shape; you can
set this rate.

With PyTorch, `gam_sae.torch` reads the activations of any module, runs the model on
changed ones, predicts what a change does to the output, and measures it:

```python
from gam_sae.torch import HookSite, measure_kl, output_fisher

site = HookSite(model, model.model.layers[12], tokens)
sae = gam_sae.fit_dictionary(site.acts.float().cpu(), 4096, active=16)
```

## Install

There is no published package yet. Building needs Rust; `cargo` fetches gam at the
commit that `Cargo.toml` names.

```sh
pip install "gam-sae[torch] @ git+https://github.com/SauersML/gam-sae"
```

## What is where

| Path | Content |
| --- | --- |
| `crates/gam-sae` | Both fits |
| `crates/gam-response` | Exact statistics of the response of a known MLP block |
| `crates/gam-sae-cli` | The `gam-sae` command |
| `crates/gam-sae-pyffi`, `gam_sae` | The Python package |
| `experiments/overcomplete_llm` | [A dictionary on a language model](experiments/overcomplete_llm/README.md): scripts and recorded results |
| `experiments/finite_response` | Exports an MLP block for the examples of `crates/gam-response` |

## License

AGPL-3.0-or-later.
