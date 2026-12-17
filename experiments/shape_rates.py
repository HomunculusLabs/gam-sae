"""How often `gam_sae.shape_of` names a shape where there is none, and finds the one there is.

python experiments/shape_rates.py CLOUDS_WITHOUT_A_SHAPE CLOUDS_WITH_A_SHAPE [SHAPE ...]

The two numbers are clouds per line; 0 leaves these lines out. Without names all shapes are measured.
"""

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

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
    "bent, noise 0.15": lambda rng, n: (
        np.c_[np.cos(bend := 0.8 * rng.normal(size=n)), np.sin(bend)]
        + 0.15 * rng.normal(size=(n, 2))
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


def codes_of_noise(active, dictionaries, fitted):
    """Shapes in the codes of 64 planes, `active` for each row of Gaussian noise.

    The noise has 32 columns whose variances fall as 1/k. The planes are random, or `fitted`
    to the noise. Returns the names for the codes as they are, those that `Dictionary.shapes`
    gives, and the mean number of rows per plane.
    """
    raw, cleared, rows = Counter(), Counter(), []
    for seed in range(dictionaries):
        rng = np.random.default_rng([active, seed])
        noise = rng.normal(size=(32000 // active, 32)) / np.sqrt(np.arange(1, 33))
        sae = gam_sae.fit_dictionary(noise if fitted else noise[:500], 128, active=2 * active)
        if not fitted:
            planes = np.linalg.qr(rng.normal(size=(64, 32, 2)))[0]
            decoder = planes.transpose(0, 2, 1).reshape(128, 32).astype(np.float32)
            sae = replace(sae, decoder=decoder, mean=np.zeros(32, np.float32))
        codes = sae.encode(noise)
        for block, shape in sae.shapes(noise, false_positive_rate=RATE, seed=seed).items():
            shown = codes.values[codes.blocks == block]
            rows.append(len(shown))
            cleared[shape.name] += 1
            if raw.total() < 200:
                raw[gam_sae.shape_of(shown, false_positive_rate=RATE, seed=seed).name] += 1
    return raw, cleared, int(np.mean(rows))


def report(what, rows, found, right):
    total = sum(found.values())
    others = {name: count for name, count in found.most_common() if name != right}
    print(f"{what:38s} {rows:5d} rows  {right} {found[right]} of {total}  {others}", flush=True)


if __name__ == "__main__":
    empty, shaped = int(sys.argv[1]), int(sys.argv[2])
    for salt, (what, draw) in enumerate(NONE.items() if empty else ()):
        for rows in (100, 500):
            found, margin = names(draw, rows, empty, salt)
            report(what, rows, found, "none")
            print(f"{'':38s} largest margin {margin:.1f} nats", flush=True)
    for fitted in (False, True) if empty else ():
        for active in (1, 4):
            raw, cleared, rows = codes_of_noise(active, -(-empty // 64), fitted)
            what = f"noise, {active} of 64 {'fitted' if fitted else 'random'} planes"
            report(what + ", raw", rows, raw, "none")
            report(what, rows, cleared, "none")
    for salt, (what, draw) in enumerate(SHAPES.items(), len(NONE)):
        if not shaped or what not in (sys.argv[3:] or SHAPES):
            continue
        for noise in (0.1, 0.2, 0.3, 0.5):

            def noisy(rng, n, draw=draw, noise=noise):
                points = draw(rng, n)
                return points + noise * rng.normal(size=points.shape)

            for rows in (100, 500):
                right = "clusters 2" if what == "clusters" else what
                found, _ = names(noisy, rows, shaped, salt)
                report(f"{what}, noise {noise}", rows, found, right)
