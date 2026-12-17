# A block dictionary on a language model

Do more atoms than dimensions explain a language model's residual stream better, and does
the model still work on the reconstruction? The dictionaries come from an earlier fit, which
`gam_sae.fit_dictionary` has replaced. Commit 02a9252 is the last one that has it, with its
program `crates/gam-sae/examples/issue_2502_overcomplete_llm.rs`. The scripts here run the
model, count, and draw.

**These results are not a success yet.** No dictionary below met its stopping rule: every
fit except PCA ran to its epoch cap. A published sparse autoencoder of the same size does
much better on the same rows.

Qwen3.5-2B-Base, layer 12, 2,048 dimensions, 50 active numbers per token, held-out articles.
"Least squares" solves the active coefficients again for the chosen atoms. The last column is
the rise of the model's loss when it sees the reconstruction, in nats per token, from 2.578.

| Dictionary | Atoms | Converged | Explained variance | With least squares | Loss rise |
| --- | --- | --- | --- | --- | --- |
| Pairs, overcomplete | 32,768 | no | 0.332 | 0.540 | 2.41, least squares 1.17 |
| Single atoms, overcomplete | 32,768 | no | 0.252 | 0.493 | 3.01 |
| Pairs, as many atoms as dimensions | 2,048 | no | 0.182 | 0.414 | 3.50 |
| PCA | 50 | yes | 0.383 | | 2.16 |
| [Published TopK autoencoder](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50) | 32,768 | | 0.700 | 0.714 | 0.25, least squares 0.21 |

Replacing the activations by themselves raises the loss by 0.0002. `results/` holds these
numbers, those of a smaller run on Qwen3.5-4B-Base, and the figures. The figures show the
unconverged overcomplete pairs.

## Run it

Needs a GPU, `transformers`, `datasets` and `matplotlib`. `$A` holds activations, `$F` fits.

| Step | Command |
| --- | --- |
| Activations | `harvest_residual_stream.py --model M --layer L --out-dir $A` |
| Fit, at commit 02a9252 | `issue_2502_overcomplete_llm --train $A/train.npy --eval $A/eval.npy --out $F/pairs --arm pairs --atoms K --block-size 2 --block-topk k` |
| Curves in the leading components, on the CPU | `fit_manifold.py --acts $A/train.npy --held-out $A/eval.npy --out-dir $F/circles --atoms K --active k` |
| The same on noise with the same covariance | the same with `--noise --out-dir $F/noise` |
| PCA and a published autoencoder | `pca_reference.py`, `qwen_sae_eval.py` |
| A trained autoencoder, against `fit_dictionary` | `../../bench/topk_baseline.py --train $A/train.npy --eval $A/eval.npy --atoms K --active k --out $F/topk` |
| Loss on the reconstruction | `splice_eval.py --acts-dir $A --arm pairs=$F/pairs/eval_recon.f32 --out splice.json` |
| What the blocks respond to | `interpret_atoms.py --fit-dir $F/pairs --acts-dir $A --topk k --block-size 2 --n-blocks G --out interp.json` |
| What the blocks do | `steer.py --fit-dir $F/pairs --acts-dir $A --atoms K --topk k --block-size 2 --out steer.json` |
| Figures | `figures.py --fit-dir $F/pairs --acts-dir $A --topk k --block-size 2 --atoms K --out-dir results` |

Held-out rows come from WikiText articles that no training row comes from. `meta.json`
records the count of shared articles, which must be 0.
