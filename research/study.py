"""Main study: how many jobs do real (unplanted) neurons have, and does squeezing a network change that?

Networks:
  width sweep  Keras 784-w-w-10 ReLU MLPs, w in WIDTHS, SEEDS seeds, trained on all of MNIST
  HPO picks    the best network of every method in runs/hpo/*.npz
For every layer-1 neuron: the probe's major-job count with straight-line valleys (tau 0.10, rho 0.5), the
count when bent paths may connect peaks, the label count (Station 1), and whether the neuron fires at all.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from labkit import load_mnist  # noqa: E402

from planted import load_weights  # noqa: E402
from probe import PCASpace, climb, count_jobs, mlp_preactivation  # noqa: E402
from validate import label_count  # noqa: E402

OUT = HERE / "runs" / "study"
WIDTHS, SEEDS = (128, 64, 32, 16, 8), (0, 1, 2)


def train_width(w, seed, epochs=6, w1=None):
    import tensorflow as tf
    from tensorflow import keras
    tf.keras.utils.set_random_seed(seed)
    trx, try_, tex, tey = (a.numpy() for a in load_mnist())
    model = keras.Sequential([keras.Input((784,)), keras.layers.Dense(w, activation="relu"),
                              keras.layers.Dense(w1 or w, activation="relu"), keras.layers.Dense(10)])
    model.compile(keras.optimizers.Adam(1e-3), keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    model.fit(trx, try_, batch_size=128, epochs=epochs, verbose=0)
    _, acc = model.evaluate(tex, tey, verbose=0)
    return [(l.kernel.numpy().T.astype(np.float64), l.bias.numpy().astype(np.float64)) for l in model.layers], float(acc)


def probe_network(name, weights, space, tex, tey, seed, extra=None):
    h = np.maximum(tex @ weights[0][0].T + weights[0][1], 0)
    acts1 = np.maximum(h @ weights[1][0].T + weights[1][1], 0)
    bend = dict(bounds=space.bounds, project=space.project)
    rows = []
    for n in range(weights[1][0].shape[0]):
        f_img = mlp_preactivation(weights, 1, n)
        fz = lambda Z: f_img(space.decode(Z))
        run = climb(fz, space.bounds, R=64, MaxGen=800, seed=seed * 1000 + n)
        P, V = space.project(run["xp"]), run["value"]
        straight = count_jobs(fz, P, V, tau=0.10, rho=0.5)
        bent = count_jobs(fz, P, V, tau=0.10, rho=0.5, bend=bend) if straight["n_major"] > 1 else straight
        rows.append(dict(network=name, neuron=n, width=weights[1][0].shape[0], seed=seed,
                         fires_on_data=bool(acts1[:, n].max() > 0), fires_in_space=straight["fires"],
                         jobs=int(straight["n_major"]), jobs_bent=int(bent["n_major"]), peaks_all=int(straight["n_all"]),
                         label=int(label_count(acts1[:, n], tey)), **(extra or {})))
    live = [r for r in rows if r["fires_on_data"]]
    dist = np.bincount([r["jobs"] for r in live], minlength=5)[:5].tolist() if live else []
    print(f"{name}: {len(live)}/{len(rows)} live neurons; job counts {dist} (index = jobs); "
          f"mean jobs {np.mean([r['jobs'] for r in live]):.2f} (bent {np.mean([r['jobs_bent'] for r in live]):.2f}); "
          f"mean label count {np.mean([r['label'] for r in live]):.2f}", flush=True)
    return rows


def main(part):
    OUT.mkdir(parents=True, exist_ok=True)
    trx, try_, tex, tey = (a.numpy() for a in load_mnist())
    space = PCASpace(trx, k=40, ball_quantile=0.95)
    rows = []
    if part == "width":
        for w in WIDTHS:
            for seed in SEEDS:
                weights, acc = train_width(w, seed)
                rows += probe_network(f"width{w}_s{seed}", weights, space, tex, tey, seed, dict(kind="width", test_acc=acc))
                (OUT / "width.json").write_text(json.dumps(rows))
    elif part == "control":
        # confound check: a layer-1 neuron's landscape has more ReLU kinks when layer 0 is wider, so vary
        # each layer's width while holding the other fixed
        configs = [(w0, 32) for w0 in (128, 64, 32, 16, 8)] + [(64, w1) for w1 in (128, 16, 8)]
        for w0, w1 in configs:
            for seed in SEEDS:
                weights, acc = train_width(w0, seed, w1=w1)
                rows += probe_network(f"w0_{w0}_w1_{w1}_s{seed}", weights, space, tex, tey, seed,
                                      dict(kind="control", w0=w0, w1=w1, test_acc=acc))
                (OUT / "control.json").write_text(json.dumps(rows))
    else:
        for path in sorted((HERE / "runs" / "hpo").glob("*.npz")):
            rows += probe_network(path.stem, load_weights(path), space, tex, tey, 0, dict(kind="hpo"))
            (OUT / "hpo.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "width")
