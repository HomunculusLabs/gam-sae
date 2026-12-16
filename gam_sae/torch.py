"""Read activations out of a PyTorch model, write changed ones back, measure the effect.

::

    site = HookSite(model, model.model.layers[12], tokens)
    sae = gam_sae.fit_dictionary(site.acts.float().cpu(), 4096, active=16)

    # The model's output when it only sees the reconstruction.
    logits = site.logits(torch.arange(len(site.acts)), sae.reconstruct(site.acts.float().cpu()))

    # What a change `delta` of row 7 does, predicted and measured.
    fisher = output_fisher(site, rank=8)
    predicted = 0.5 * np.square(fisher.factors[7].T @ delta).sum()
    measured = measure_kl(site, [7], [delta]).kl[0]
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray

from . import _rust

__all__ = ["HookSite", "MeasuredKL", "OutputFisher", "measure_kl", "output_fisher"]


def _main_tensor(output: Any) -> torch.Tensor:
    """The tensor of a module's output: itself, its ``.logits``, or a tuple's first item."""
    if isinstance(output, tuple):
        output = output[0]
    output = getattr(output, "logits", output)
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"expected a tensor, a tuple or an output with .logits; got {type(output)}")
    return output


class HookSite:
    """The output of one module of ``model`` on ``inputs``, and the logits it leads to.

    ``acts`` is that output with one row per token, ``(n, p)``. An output of shape
    ``(batch, positions, p)`` holds one sequence per batch entry. ``model(inputs)`` returns
    logits, an object with ``.logits``, or a tuple that starts with either.
    """

    def __init__(self, model: torch.nn.Module, module: torch.nn.Module, inputs: Any) -> None:
        self._model, self._module, self._inputs = model, module, inputs
        outputs: list[torch.Tensor] = []
        handle = module.register_forward_hook(
            lambda _module, _args, output: outputs.append(_main_tensor(output))
        )
        try:
            with torch.no_grad():
                model(inputs)
        finally:
            handle.remove()
        if len(outputs) != 1:
            raise ValueError(
                f"the module must run once per forward pass; it ran {len(outputs)} times"
            )
        self.acts = outputs[0].detach().reshape(-1, outputs[0].shape[-1])
        self._length = outputs[0].shape[-2] if outputs[0].dim() == 3 else len(self.acts)

    def sequence_end(self, row: int) -> int:
        """One past the last row of the sequence that holds ``row``."""
        return (row // self._length + 1) * self._length

    def logits(self, rows: Any, values: Any) -> torch.Tensor:
        """The logits ``(n, classes)`` when activation rows ``rows`` are ``values``.

        Differentiable in ``values``, which are rounded to the model's own dtype.
        """
        flat = self.acts.index_copy(
            0,
            torch.as_tensor(rows, device=self.acts.device),
            torch.as_tensor(values, device=self.acts.device).to(self.acts.dtype),
        )

        def splice(_module: torch.nn.Module, _args: Any, output: Any) -> Any:
            patched = flat.reshape(_main_tensor(output).shape)
            return (patched, *output[1:]) if isinstance(output, tuple) else patched

        handle = self._module.register_forward_hook(splice)
        try:
            out = _main_tensor(self._model(self._inputs))
        finally:
            handle.remove()
        return out.reshape(-1, out.shape[-1])


class OutputFisher(NamedTuple):
    """How strongly the output distribution reacts to a small change of each activation."""

    factors: NDArray[np.float32]
    """``(n, p, rank)``. A small change ``d`` of row ``i`` costs
    ``|factors[i].T @ d|^2 / 2`` nats."""
    missed: NDArray[np.float32]
    """``(n,)`` estimated trace of the metric that the factors leave out."""


def _columns(apply: Callable[[torch.Tensor], torch.Tensor], block: torch.Tensor) -> torch.Tensor:
    """``apply`` to each trailing column. Not ``vmap``: the model runs under hooks."""
    return torch.stack([apply(column) for column in block.unbind(-1)], dim=-1)


def _jvp(
    function: Callable[[torch.Tensor], torch.Tensor], at: torch.Tensor, tangent: torch.Tensor
) -> torch.Tensor:
    try:
        return torch.func.jvp(function, (at,), (tangent,))[1]
    except (RuntimeError, NotImplementedError) as error:
        if "attention" in str(error).lower():
            raise RuntimeError(
                "this attention kernel has no forward-mode derivative; load the model with "
                f'attn_implementation="eager". PyTorch said: {error}'
            ) from error
        raise


def output_fisher(
    site: HookSite,
    *,
    rank: int,
    downstream: bool = False,
    oversample: int = 4,
    power_steps: int = 2,
    trace_probes: int = 8,
    seed: int = 0,
) -> OutputFisher:
    """The leading ``rank`` directions of ``J^T F J`` at every row.

    ``J`` is the derivative of the logits in the activation and ``F`` the Fisher
    information of the softmax. By default the logits are those of the row's own
    position; with ``downstream`` they are those and all later ones of its sequence.
    ``oversample`` and ``power_steps`` control the eigensolver, and ``trace_probes`` the
    estimate of what the factors miss, which is exact from ``p`` probes on.
    """
    n, p = site.acts.shape
    if not 1 <= rank <= p or trace_probes < 1:
        raise ValueError(f"rank must be in 1..{p} and trace_probes positive")
    dtype = torch.promote_types(site.acts.dtype, torch.float32)
    device = site.acts.device

    def to_numpy(tensor: torch.Tensor) -> NDArray[np.float64]:
        return np.ascontiguousarray(tensor.detach().to("cpu", torch.float64).numpy())

    def to_torch(array: NDArray[np.float64]) -> torch.Tensor:
        return torch.from_numpy(array).to(device, dtype)

    factors = np.empty((n, p, rank), dtype=np.float32)
    missed = np.empty(n, dtype=np.float32)
    for row in range(n):
        x = site.acts[row].to(dtype)
        positions = slice(row, site.sequence_end(row) if downstream else row + 1)

        def outputs(value: torch.Tensor, row: int = row, at: slice = positions) -> torch.Tensor:
            return site.logits([row], value[None])[at].to(dtype)

        logits, pullback, *_ = torch.func.vjp(outputs, x)
        probabilities = logits.detach().softmax(-1)[..., None]

        def centred_jvp(block: NDArray[np.float64]) -> torch.Tensor:
            """``J`` applied to each column, minus its mean under the softmax."""
            change = _columns(lambda v: _jvp(outputs, x, v), to_torch(block))  # noqa: B023
            return change - (probabilities * change).sum(-2, keepdim=True)  # noqa: B023

        def product(block: NDArray[np.float64]) -> NDArray[np.float64]:
            weighted = probabilities * centred_jvp(block)  # noqa: B023
            return to_numpy(_columns(lambda u: pullback(u)[0], weighted))  # noqa: B023

        def forms(block: NDArray[np.float64]) -> NDArray[np.float64]:
            return to_numpy((probabilities * centred_jvp(block).square()).sum((0, 1)))  # noqa: B023

        values, vectors = _rust.psd_top_eigenpairs(
            product, p, rank, oversample, power_steps, seed + row
        )
        factors[row] = vectors * np.sqrt(np.maximum(values, 0.0))
        missed[row] = _rust.psd_deflated_trace(forms, vectors, trace_probes, seed + row)
    return OutputFisher(factors, missed)


class MeasuredKL(NamedTuple):
    """``KL(output before || output after)`` of some changes, in nats."""

    kl: NDArray[np.float64]
    rounding: NDArray[np.float64]
    """What rounding of the logits alone can produce. A smaller ``kl`` shows nothing."""


def measure_kl(site: HookSite, rows: ArrayLike, deltas: ArrayLike) -> MeasuredKL:
    """Add ``deltas[i]`` to activation row ``rows[i]``, one at a time, and run the model.

    The divergence is that of the row's own position. A zero change gives zero on a
    deterministic model, and otherwise measures the model's own noise.
    """
    rows, deltas = np.asarray(rows, dtype=np.int64), np.asarray(deltas, dtype=np.float64)
    if deltas.shape != (len(rows), site.acts.shape[1]):
        raise ValueError(f"deltas must be {(len(rows), site.acts.shape[1])}; got {deltas.shape}")
    kl, rounding = np.empty(len(rows)), np.empty(len(rows))
    with torch.no_grad():
        for i, (row, delta) in enumerate(zip(rows.tolist(), deltas, strict=True)):
            x = site.acts[row]
            before = site.logits([row], x[None])[row]
            after = site.logits([row], (x.double() + torch.from_numpy(delta).to(x.device))[None])[
                row
            ]
            logit_format = str(before.dtype).removeprefix("torch.")
            before, after = before.double(), after.double()
            log_p, log_q = before.log_softmax(-1), after.log_softmax(-1)
            kl[i] = (log_p.exp() * (log_p - log_q)).sum().item()
            rounding[i] = _rust.kl_rounding_band(
                logit_format,
                len(before),
                torch.maximum(before.abs().max(), after.abs().max()).item(),
                (after - before).abs().max().item(),
            )
    return MeasuredKL(kl, rounding)
