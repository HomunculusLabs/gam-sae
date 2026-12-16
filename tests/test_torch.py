"""The hook site and the measurements on models whose derivatives are known."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gam_sae.torch import HookSite, measure_kl, output_fisher


class Model(torch.nn.Module):
    """``logits = head(x)``, or ``head(x_1 + ... + x_t)`` at position ``t`` when causal.

    Like a transformer, its block returns a tuple and its output holds ``.logits``.
    """

    def __init__(self, weight: np.ndarray, causal: bool = False) -> None:
        super().__init__()
        self.block = Block()
        self.head = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        self.head.weight.data = torch.from_numpy(weight)
        self.causal = causal

    def forward(self, x: torch.Tensor) -> SimpleNamespace:
        hidden = self.block(x)[0]
        return SimpleNamespace(logits=self.head(hidden.cumsum(-2) if self.causal else hidden))


class Block(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return x, None


def exact_metric(weight: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    logits = weight @ hidden
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return weight.T @ (np.diag(p) - np.outer(p, p)) @ weight


def squares(factors: np.ndarray) -> np.ndarray:
    return factors.astype(np.float64) @ factors.astype(np.float64).transpose(0, 2, 1)


@pytest.fixture
def setup() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    return rng.standard_normal((6, 5)), rng.standard_normal((2, 3, 5))


def test_fisher_is_the_leading_part_of_the_exact_metric(setup) -> None:
    weight, x = setup
    model = Model(weight)
    fisher = output_fisher(
        HookSite(model, model.block, torch.from_numpy(x)), rank=2, power_steps=6, trace_probes=5
    )
    for row, hidden in enumerate(x.reshape(-1, 5)):
        values, vectors = np.linalg.eigh(exact_metric(weight, hidden))
        leading = (vectors[:, -2:] * values[-2:]) @ vectors[:, -2:].T
        np.testing.assert_allclose(squares(fisher.factors)[row], leading, atol=1e-4)
        assert fisher.missed[row] == pytest.approx(values[:-2].sum(), abs=1e-4)


def test_downstream_adds_the_later_positions_of_the_same_sequence(setup) -> None:
    weight, x = setup
    model = Model(weight, causal=True)
    fisher = output_fisher(
        HookSite(model, model.block, torch.from_numpy(x)), rank=5, downstream=True
    )
    hidden = x.cumsum(1)
    for sequence in range(2):
        for position in range(3):
            exact = sum(exact_metric(weight, hidden[sequence, t]) for t in range(position, 3))
            found = squares(fisher.factors)[3 * sequence + position]
            np.testing.assert_allclose(found, exact, atol=1e-4)


def test_measured_kl_agrees_with_the_metric_for_a_small_change(setup) -> None:
    weight, x = setup
    model = Model(weight)
    site = HookSite(model, model.block, torch.from_numpy(x))
    delta = 1e-3 * np.arange(1.0, 6.0)
    measured = measure_kl(site, [4, 4], [delta, 0 * delta])
    predicted = 0.5 * delta @ exact_metric(weight, x.reshape(-1, 5)[4]) @ delta
    assert measured.kl[0] == pytest.approx(predicted, rel=0.02)
    assert measured.kl[1] == 0.0
    assert measured.rounding[0] < 1e-3 * measured.kl[0]


def test_a_bfloat16_model(setup) -> None:
    weight, x = setup
    model = Model(weight).to(torch.bfloat16)
    site = HookSite(model, model.block, torch.from_numpy(x).to(torch.bfloat16))
    rounded = model.head.weight.double().detach().numpy()
    exact = exact_metric(rounded, site.acts[0].double().numpy())
    np.testing.assert_allclose(
        squares(output_fisher(site, rank=5).factors)[0], exact, atol=0.05 * np.trace(exact)
    )
    measured = measure_kl(site, [0], [np.ones(5)])
    # Logits below 8 are at least 2^-5 apart in bfloat16.
    assert measured.kl[0] > measured.rounding[0] > 1e-5


def test_replacing_every_row_is_running_on_the_replacement(setup) -> None:
    weight, x = setup
    model = Model(weight, causal=True)
    site = HookSite(model, model.block, torch.from_numpy(x))
    other = torch.from_numpy(x[::-1].copy())
    torch.testing.assert_close(
        site.logits(torch.arange(6), other.reshape(6, 5)), model(other).logits.reshape(6, 6)
    )


def test_an_attention_kernel_without_a_derivative_says_what_to_do(setup, monkeypatch) -> None:
    def refuse(*_: object) -> None:
        raise RuntimeError("forward AD with aten::_scaled_dot_product_flash_attention")

    monkeypatch.setattr(torch.func, "jvp", refuse)
    model = Model(setup[0])
    with pytest.raises(RuntimeError, match='attn_implementation="eager"'):
        output_fisher(HookSite(model, model.block, torch.from_numpy(setup[1])), rank=1)
