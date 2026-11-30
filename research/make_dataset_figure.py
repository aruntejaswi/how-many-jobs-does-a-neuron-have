"""Dataset figure for the paper: real MNIST digits, their 40-PC reconstructions, and random points of the
probe's search space (the 95% ellipsoid in 40-PC space). Writes ../paper/figures/dataset_samples.png."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from labkit import load_mnist  # noqa: E402
from probe import PCASpace  # noqa: E402

trx, try_, tex, tey = (a.numpy() for a in load_mnist())
space = PCASpace(trx, k=40, ball_quantile=0.95)
real = np.stack([tex[np.flatnonzero(tey == d)[0]] for d in range(10)])
recon = space.decode(space.encode(real))
rng = np.random.default_rng(0)
rand = space.decode(rng.uniform(*space.bounds, (10, 40)))
rows = [("MNIST test digits", real), ("40-PC reconstruction", recon), ("Random search-space points", rand)]
fig, axes = plt.subplots(3, 10, figsize=(10, 3.4))
for r, (name, imgs) in enumerate(rows):
    for c in range(10):
        ax = axes[r, c]; ax.imshow(imgs[c].reshape(28, 28), cmap="gray_r", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
    axes[r, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9)
fig.tight_layout()
fig.savefig(HERE.parent / "paper" / "figures" / "dataset_samples.png", dpi=200, bbox_inches="tight")
print("ok")
