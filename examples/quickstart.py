"""Find features that turn, read their angle, and turn one: a few seconds on a CPU.

The data stand in for a layer's activations. Each row holds one of six features. A
feature is a circle in its own plane of a five-dimensional space, like the day of the
week or the hour of the day, so there are more features than dimensions.
"""

import numpy as np

import gam_sae

rng = np.random.default_rng(0)
planes = np.stack([np.linalg.qr(rng.standard_normal((5, 2)))[0].T for _ in range(6)])
feature = rng.integers(6, size=600)
hour = rng.uniform(0, 24, size=600)
angle = 2 * np.pi * hour / 24
circle = np.stack([np.cos(angle), np.sin(angle)], axis=1)
activations = np.einsum("ni,nip->np", circle, planes[feature]) + 0.02 * rng.standard_normal(
    (600, 5)
)

sae = gam_sae.fit_manifold(activations, 6, active=1, shape="circle")
print(sae)

# Which atom holds feature 0, and where on it does each of its rows sit?
atoms, turns = sae.encode(activations)
rows = feature == 0
atom = int(np.bincount(atoms[rows, 0]).argmax())
rows &= atoms[:, 0] == atom
print(f"atom {atom} holds {rows.sum()} of the {(feature == 0).sum()} rows of feature 0")

# Move one of them by an eighth of a turn. That is three hours, one way or the other.
row = int(np.flatnonzero(rows)[0])
moved = activations[row] + sae.steer(atom, turns[row], turns[row] + 1 / 8)[0]
x, y = planes[0] @ moved
moved_hour = np.arctan2(y, x) * 24 / (2 * np.pi)
moved_by = abs((moved_hour - hour[row] + 12) % 24 - 12)
print(f"steering moved the hour from {hour[row]:.1f} to {moved_hour % 24:.1f}")
