"""Ground truth for the probe: networks with planted neurons whose number of jobs we choose.

A Keras 784 -> 64 -> 64 -> 10 ReLU MLP is trained on MNIST with an extra loss that forces chosen layer-1
neurons to fire exactly when the digit is in a set S (binary cross-entropy on the neuron's pre-activation).
  |S| = 1  -> one job
  |S| = 2  -> two jobs, digits chosen to look unalike
  |S| = 3  -> three jobs, digits chosen to look unalike
  related  -> two look-alike digits (e.g. {4, 9}); exploratory, since "one job or two" is ambiguous here
The weights are exported as NumPy arrays so the probe (probe.py) can examine them.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from labkit import load_mnist  # noqa: E402

OUT = Path(__file__).parent / "runs" / "planted"


def digit_similarity(x, y):
    """Cosine similarity of centred class-mean images (the measure from Lab 4 / Station 4)."""
    means = np.stack([x[y == c].mean(0) for c in range(10)])
    means = means - means.mean(0)
    unit = means / np.linalg.norm(means, axis=1, keepdims=True)
    return unit @ unit.T


def choose_sets(sim, rng):
    """Planted digit sets: 4 singles, 4 unalike pairs, 4 unalike triples, 2 look-alike pairs."""
    singles = [[int(d)] for d in rng.choice(10, 4, replace=False)]
    pairs = sorted(itertools.combinations(range(10), 2), key=lambda p: sim[p])
    unalike_pairs = [list(p) for p in pairs[:12]]
    rng.shuffle(unalike_pairs)
    triples = sorted(itertools.combinations(range(10), 3),
                     key=lambda t: sim[t[0], t[1]] + sim[t[0], t[2]] + sim[t[1], t[2]])
    unalike_triples = [list(t) for t in triples[:20]]
    rng.shuffle(unalike_triples)
    related = [list(p) for p in pairs[-2:]]
    sets = ([("single", s) for s in singles] + [("pair", p) for p in unalike_pairs[:4]]
            + [("triple", t) for t in unalike_triples[:4]] + [("related", r) for r in related])
    return sets


def build_and_train(seed, sets, epochs=6, aux_weight=1.0):
    import tensorflow as tf
    from tensorflow import keras

    tf.keras.utils.set_random_seed(seed)
    trx, try_, tex, tey = (a.numpy() for a in load_mnist())
    planted_idx = np.arange(len(sets))
    targets = np.zeros((len(trx), len(sets)), dtype=np.float32)
    for k, (_, S) in enumerate(sets):
        targets[:, k] = np.isin(try_, S)

    inp = keras.Input((784,))
    h0 = keras.layers.Dense(64, activation="relu", name="h0")(inp)
    h1_pre = keras.layers.Dense(64, name="h1_pre")(h0)
    h1 = keras.layers.ReLU()(h1_pre)
    logits = keras.layers.Dense(10, name="out")(h1)
    model = keras.Model(inp, [logits, h1_pre])

    ce = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    bce = keras.losses.BinaryCrossentropy(from_logits=True)
    opt = keras.optimizers.Adam(1e-3)

    @tf.function
    def step(x, y, t):
        with tf.GradientTape() as tape:
            lg, pre = model(x, training=True)
            loss = ce(y, lg) + aux_weight * bce(t, tf.gather(pre, planted_idx, axis=1))
        opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss

    ds = tf.data.Dataset.from_tensor_slices((trx, try_, targets)).shuffle(60000, seed=seed).batch(128)
    for ep in range(epochs):
        for x, y, t in ds:
            loss = step(x, y, t)
        print(f"  seed {seed} epoch {ep + 1}/{epochs} loss {float(loss):.3f}")

    lg, pre = model.predict(tex, verbose=0, batch_size=2000)
    acc = float((lg.argmax(1) == tey).mean())
    planted_acc = [float(((pre[:, k] > 0) == np.isin(tey, S)).mean()) for k, (_, S) in enumerate(sets)]
    weights = [(model.get_layer(n).kernel.numpy().T, model.get_layer(n).bias.numpy()) for n in ("h0", "h1_pre", "out")]
    return weights, acc, planted_acc


def main(seeds=(0, 1, 2, 3, 4)):
    OUT.mkdir(parents=True, exist_ok=True)
    trx, try_, _, _ = (a.numpy() for a in load_mnist())
    sim = digit_similarity(trx, try_)
    for seed in seeds:
        sets = choose_sets(sim, np.random.default_rng(seed))
        weights, acc, planted_acc = build_and_train(seed, sets)
        np.savez(OUT / f"seed{seed}.npz", **{f"W{l}": w for l, (w, _) in enumerate(weights)},
                 **{f"b{l}": b for l, (_, b) in enumerate(weights)})
        meta = {"seed": seed, "test_acc": acc, "sets": [{"kind": k, "digits": S, "neuron": i, "fires_correctly": a}
                                                          for i, ((k, S), a) in enumerate(zip(sets, planted_acc))]}
        (OUT / f"seed{seed}.json").write_text(json.dumps(meta, indent=1))
        print(f"seed {seed}: test acc {acc:.3f}; planted neurons fire correctly on "
              f"{np.mean(planted_acc):.1%} of test digits (worst {min(planted_acc):.1%})")


def load_weights(path):
    d = np.load(path)
    return [(d[f"W{l}"].astype(np.float64), d[f"b{l}"].astype(np.float64)) for l in range(3)]


if __name__ == "__main__":
    main()
