"""How often `gam_sae.shape_of` names a shape where there is none, and finds the one there is.

python experiments/shape_rates.py [clouds without a shape per line] [clouds with a shape per line]
"""

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import gam_sae

RATE = 0.01


def on_ring(rng, rows):
    angle = rng.uniform(0, 2 * np.pi, rows)
    return np.c_[np.cos(angle), np.sin(angle)]


def on_sphere(rng, rows):
    points = rng.normal(size=(rows, 3))
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def beside(column, columns=2):
    """One informative column and zeros."""
    return np.pad(column[:, None], ((0, 0), (0, columns - 1)))


# Clouds without a shape, with the noise that is part of them.
NONE = {
    "Gaussian, round": lambda rng, n: rng.normal(size=(n, 2)),
    "Gaussian, axes 1 : 0.7": lambda rng, n: rng.normal(size=(n, 2)) * [1, 0.7],
    "Gaussian, axes 1 : 0.2": lambda rng, n: rng.normal(size=(n, 2)) * [1, 0.2],
    "Gaussian, round, 3 columns": lambda rng, n: rng.normal(size=(n, 3)),
    "Student t, 3 degrees": lambda rng, n: (
        rng.normal(size=(n, 2)) / np.sqrt(rng.chisquare(3, (n, 1)) / 3)
    ),
    "filled disc, noise 0.1": lambda rng, n: (
        on_ring(rng, n) * np.sqrt(rng.uniform(size=(n, 1))) + 0.1 * rng.normal(size=(n, 2))
    ),
    "filled square, noise 0.1": lambda rng, n: (
        rng.uniform(-1, 1, (n, 2)) + 0.1 * rng.normal(size=(n, 2))
    ),
}

# Shapes of radius, half-length, half-distance or mean length 1, before the noise.
SHAPES = {
    "ring": on_ring,
    "sphere": on_sphere,
    "line": lambda rng, n: beside(rng.uniform(-1, 1, n)),
    "ray": lambda rng, n: beside(rng.exponential(size=n)),
    "clusters": lambda rng, n: beside(rng.choice([-1.0, 1.0], n)),
}


def names(draw, rows, draws, salt):
    """The names of `draws` clouds, and the largest margin of a shape over no shape, in nats."""

    def judged(seed):
        points = draw(np.random.default_rng([salt, rows, seed]), rows)
        return gam_sae.shape_of(points, false_positive_rate=RATE, seed=seed)

    with ThreadPoolExecutor() as pool:
        shapes = list(pool.map(judged, range(draws)))
    found = Counter(s.name + (f" {s.count}" if s.name == "clusters" else "") for s in shapes)
    return found, rows * max(shape.gain for shape in shapes)


def report(what, rows, found, right):
    total = sum(found.values())
    others = {name: count for name, count in found.most_common() if name != right}
    print(f"{what:38s} {rows:5d} rows  {right} {found[right]} of {total}  {others}", flush=True)


if __name__ == "__main__":
    empty, shaped = (int(value) for value in (*sys.argv[1:], "1000", "100")[:2])
    for salt, (what, draw) in enumerate(NONE.items()):
        for rows in (100, 500):
            found, margin = names(draw, rows, empty, salt)
            report(what, rows, found, "none")
            print(f"{'':38s} largest margin {margin:.1f} nats", flush=True)
    for salt, (what, draw) in enumerate(SHAPES.items(), len(NONE)):
        for noise in (0.1, 0.2, 0.3, 0.5):

            def noisy(rng, n, draw=draw, noise=noise):
                points = draw(rng, n)
                return points + noise * rng.normal(size=points.shape)

            for rows in (100, 500):
                right = "clusters 2" if what == "clusters" else what
                found, _ = names(noisy, rows, shaped, salt)
                report(f"{what}, noise {noise}", rows, found, right)
