"""The Gumbel temperature schedule shared by the SAE fit and its torch lane."""

from __future__ import annotations

from typing import Any, Literal

from ._binding import rust_module


class GumbelTemperatureSchedule:
    """Deterministic Gumbel temperature schedule descriptor.

    Holds the schedule fields plus an iteration counter. Supports both call
    styles in the codebase:

    * stateless — ``current_tau(iter_count)`` evaluates the decay at an
      explicit step without mutating ``self``;
    * stateful — ``step()`` advances the internal ``iter_count`` and returns
      the temperature at the new step.

    The decay arithmetic lives in exactly one place: the Rust
    ``gam_sae::manifold::GumbelTemperatureSchedule`` reached through the
    ``gumbel_schedule_tau`` FFI.
    """

    __slots__ = ("tau_start", "tau_min", "decay", "rate", "steps", "iter_count")

    decay: Literal["geometric", "linear", "reciprocal_iter"]

    def __init__(
        self,
        tau_start: float,
        tau_min: float,
        decay: str = "geometric",
        rate: float | None = None,
        steps: int | None = None,
        iter_count: int = 0,
    ) -> None:
        self.tau_start = float(tau_start)
        self.tau_min = float(tau_min)
        self.decay = str(decay).lower().replace("-", "_")  # type: ignore[assignment]
        # A geometric schedule takes exactly one of an explicit `rate` or the
        # (tau_start, tau_min, steps) endpoints; there is no default rate. The
        # Rust descriptor parser derives the rate from `steps` and validates
        # every field; parsing it once here refuses a bad schedule at
        # construction.
        self.rate = rate
        self.steps = steps
        self.iter_count = int(iter_count)
        self.current_tau()

    def to_rust_descriptor(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "tau_start": self.tau_start,
            "tau_min": self.tau_min,
            "decay": self.decay,
            "iter_count": self.iter_count,
        }
        if self.rate is not None:
            out["rate"] = float(self.rate)
        if self.steps is not None:
            out["steps"] = int(self.steps)
        return out

    def current_tau(self, iter_count: int | None = None) -> float:
        """Temperature at ``iter_count`` (defaults to the internal counter),
        evaluated by the Rust ``GumbelTemperatureSchedule``."""
        step = self.iter_count if iter_count is None else int(iter_count)
        return float(
            rust_module().gumbel_schedule_tau(self.to_rust_descriptor(), int(step))
        )

    def step(self) -> float:
        """Advance the internal counter and return the temperature there."""
        self.iter_count += 1
        return self.current_tau()
