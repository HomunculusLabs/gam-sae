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

Start with `fit_dictionary`. `fit_manifold` is much slower. Where many circles share a small
space it can fail or stop at a poor fit, so check `explained_variance`.

## Example

[`examples/quickstart.py`](examples/quickstart.py) runs in under a second on a CPU. It
plants six circles in eight dimensions, finds them, and turns one point by three hours:

```python
sae = gam_sae.fit_dictionary(activations, 12, active=2)  # blocks of two atoms
codes = sae.encode(activations)
turned = codes.values[row] @ rotation
moved = activations[row] + sae.decode(gam_sae.Codes(codes.blocks[row], turned)) - sae.reconstruct(activations[row])
```

With PyTorch, `gam_sae.torch` reads the activations of any module, runs the model on
changed ones, predicts what a change does to the output, and measures it:

```python
from gam_sae.torch import HookSite, measure_kl, output_fisher

site = HookSite(model, model.model.layers[12], tokens)
sae = gam_sae.fit_dictionary(site.acts.float().cpu(), 4096, active=16)
```

## Is it a shape, or noise?

`sae.shapes(activations)` names what the codes of each block of two trace: a `ray`, a
`line`, a `ring`, `clusters`, or `none`. `gam_sae.shape_of(points)` does the same for any
cloud of points in two or more columns, where it also knows a `sphere`. Part of the points
may lie in a cloud beside the shape.

A shape is named only if it describes the points better than clouds without one do, and
stands out more than in 99 comparison clouds (`false_positive_rate=0.01`). For the codes of
a dictionary this needs care: a block is only used where its codes are large, so even on
noise they leave the centre empty and look like a ring. `shapes` takes that effect out.
Without this, 697 of 800 blocks on noise were given a shape.

Where the blocks share rows — which a dictionary makes by design — the verdict follows the
co-occurrence, not the geometry: measured on rows built from eight co-occurring circles,
every block gets the same verdict and a p-value at the floor, whatever plane the start put
it on. `sae.block_report(activations)` reports what the fit itself can still say there:
each verdict beside the radial law of the block's raw codes. The cut between a block's real
picks and the noise picks the pursuit hands it is fitted to the block's own lengths, and
its spread is read against the median of the other blocks, so nothing in the report knows
the scale of the data. On those same circles it flags every block that holds a
superposition of circles or another block's rows — aligned or not — and no healthy block.
On an overcomplete fit — more blocks than the data needs — the spare blocks can settle
into one another's span, and the pursuit's late picks then get least squares codes tens to
hundreds of times the rows they explain: the report reads that blow-up (a cv2 far above
any law's reach), and its population calibration goes blind with it.

Clouds without a shape that were given one, where 1 in 100 was asked for:

| Cloud | 100 points | 500 points |
| --- | --- | --- |
| Gaussian, four forms | 22 of 4,000 | 19 of 4,000 |
| Student t, 3 degrees of freedom | 4 of 1,000 | 0 of 1,000 |
| filled disc | 9 of 1,000 | 0 of 1,000 |
| filled square | 27 of 1,000 | 42 of 1,000 |
| codes of random planes on noise | | 25 of 2,048 |
| codes of planes fitted to that noise | | 32 of 2,048 |

Clouds that were named right, out of 100 with 100 points / 100 with 500 points. Radius,
half-length, half-distance or mean length is 1, and the noise is per column:

| Shape | noise 0.1 | 0.2 | 0.3 | 0.5 |
| --- | --- | --- | --- | --- |
| ring | 100 / 100 | 100 / 100 | 84 / 100 | 10 / 64 |
| sphere | 100 / 100 | 91 / 100 | 18 / 99 | 0 / 11 |
| line | 55 / 88 | 33 / 92 | 14 / 87 | 1 / 30 |
| ray | 100 / 100 | 95 / 100 | 85 / 100 | 76 / 100 |
| two clusters | 99 / 100 | 99 / 100 | 99 / 100 | 36 / 76 |

Nearly all misses are `none`. A line needs many points, because the shadow of a flat disc
looks much like it. [`experiments/shape_rates.py`](experiments/shape_rates.py) measures both
tables.

The name is the best of these few descriptions, not proof of one:

- A skewed cloud is called a `ray`: with a gamma law of shape 2 along one axis, 44 of 48
  clouds of 100 points and all 48 of 500.
- Two clouds that overlap, two standard deviations apart, are at times called a `line`: 18
  of 48 with 500 points.
- A short bent band is given a shape in 330 of 1,000 clouds of 100 points, mostly `ring`,
  and in 11 of 1,000 with 500.

The first two come from a shorter run, which is not part of the script.

[`examples/language_model.py`](examples/language_model.py) shows what this finds in GPT-2
small, in about eight minutes on 16 processor cores. Of 512 planes 181 have a shape, most of
them clusters. On noise with the same covariance 3 do. It also shows what the dictionary
misses. The names of the months lie on a circle in the order of the calendar, which can be
seen with the labels in hand. The dictionary gives all twelve the same direction.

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
