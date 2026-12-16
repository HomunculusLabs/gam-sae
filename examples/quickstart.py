"""Find features that turn, read their angle, and turn one: under a second on a CPU.

The data stand in for a layer's activations. Each row holds one of six features. A
feature is a circle in its own plane of an eight-dimensional space, like the hour of
the day. The dictionary has twelve atoms, so it is overcomplete.

The fit finds a local optimum. With other data it can stop where two blocks share a
feature; `explained_variance` is then nearer 0.95 than 1.
"""

import numpy as np

import gam_sae

rng = np.random.default_rng(1)
planes = np.stack([np.linalg.qr(rng.standard_normal((8, 2)))[0].T for _ in range(6)])
feature = rng.integers(6, size=1200)
hour = rng.uniform(0, 24, size=1200)
angle = 2 * np.pi * hour / 24
circle = np.stack([np.cos(angle), np.sin(angle)], axis=1)
noise = 0.02 * rng.standard_normal((1200, 8))
activations = np.einsum("ni,nip->np", circle, planes[feature]) + noise

# Blocks of two atoms, one block for each row.
sae = gam_sae.fit_dictionary(activations, 12, active=2)
print(f"explained variance {sae.explained_variance:.3f} after {sae.epochs} epochs")

codes = sae.encode(activations)
block = np.bincount(codes.blocks[feature == 0, 0]).argmax()
found = np.flatnonzero((feature == 0) & (codes.blocks[:, 0] == block))
print(f"block {block} holds {len(found)} of the {(feature == 0).sum()} rows of feature 0")

# A row's position in the block is a point on a circle. Turn it by an eighth: that is
# three hours, one way or the other.
row = found[:1]
c = s = np.sqrt(0.5)
turned = codes.values[row] @ np.array([[c, s], [-s, c]], dtype=np.float32)
change = sae.decode(gam_sae.Codes(codes.blocks[row], turned)) - sae.reconstruct(activations[row])
x, y = planes[0] @ (activations[row] + change)[0]
new_hour = np.arctan2(y, x) * 24 / (2 * np.pi) % 24
moved_by = abs((new_hour - hour[row[0]] + 12) % 24 - 12)
print(f"the hour moved from {hour[row[0]]:.1f} to {new_hour:.1f}")
