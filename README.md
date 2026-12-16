# gam-sae

Sparse autoencoders with manifold-valued latents, dictionaries, crosscoders and
the torch bridge, built on the [gam](https://github.com/SauersML/gam) engine.
Each latent atom carries smooth coordinates on a circle, sphere, torus or
Euclidean patch, and gam's penalized likelihood (REML) chooses the smoothing
and sparsity strengths.

| Path | What it is |
| --- | --- |
| `crates/gam-sae` | Manifold SAE terms, sparse and block-sparse dictionaries, layer transport, spectral audits |
| `crates/gam-response` | Finite-response calculus of known network blocks |
| `crates/gam-sae-cli` | The `gam-sae` command (`gam-sae crosscoder`) |
| `crates/gam-sae-pyffi`, `gam_sae/` | The `gam_sae` Python package, on top of `gamfit` |
| `docs/` | [Manifold SAEs](docs/manifold-sae.md), [the torch bridge](docs/torch.md), [curved frames](docs/inframe-curved-frames.md) |
| `experiments/` | [An overcomplete dictionary on a language model](experiments/overcomplete_llm/README.md) with its results, and the block exporter of `crates/gam-response` |

## Build

The Rust crates take gam from one pinned commit of its repository (see
`[workspace.dependencies]` in `Cargo.toml`), so `cargo` needs network access
the first time.

```sh
cargo check --workspace
cargo test -p gam-response
```

The Python package needs `gamfit` built from the same gam commit, and torch for
`gam_sae.torch`:

```sh
pip install "gamfit @ git+https://github.com/SauersML/gam.git@d9d9f9f6e5f993d19752c88655bcb48934915aa5"
pip install .
```

```python
import gam_sae

fit = gam_sae.sae_manifold_fit(activations, K=32, d_atom=1)
print(fit.reconstruction_r2)
fit.save("sae.json")
```

There are no published packages yet.

## License

AGPL-3.0-or-later.
