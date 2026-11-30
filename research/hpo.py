"""The course's required HPO comparison table, on MNIST with a 2-hidden-layer ReLU MLP.

Search space: units in each hidden layer (4..128), learning rate (log10 in [-4, -2]), batch size (2^5..2^8).
Two hidden layers are fixed because the probe needs layer-1 neurons (layer-0 neurons always have one job).
Fitness (minimized) = validation error + LAMBDA * params / MAX_PARAMS: maximize accuracy, minimize size.
Methods, each with a budget of BUDGET trained models per run:
  baseline (784-64-64-10, the labs' net), Keras Tuner Random / Hyperband / Bayesian, ES(1+1) 1/5 (es1115,
  the user's HW3 settings), binary GA (the user's HW4 GA).
Every method's best network is saved for the probe.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from labkit import load_mnist  # noqa: E402

from es1115 import HW3, es1115  # noqa: E402
from ga import decode, genetic_algorithm  # noqa: E402

OUT = HERE / "runs" / "hpo"
LAMBDA, BUDGET, MAX_EPOCHS = 0.02, 40, 5
BOUNDS = [(4, 128), (4, 128), (-4.0, -2.0), (5, 8)]          # units1, units2, log10(lr), log2(batch)
MAX_PARAMS = 784 * 128 + 128 + 128 * 128 + 128 + 128 * 10 + 10


def data(n_train=20000, n_val=10000):
    trx, try_, tex, tey = (a.numpy() for a in load_mnist())
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(trx))
    tr, va = idx[:n_train], idx[n_train:n_train + n_val]
    return trx[tr], try_[tr], trx[va], try_[va], tex, tey


DATA = None


def round_hparams(x):
    """Integers for units and log2(batch); 3 decimals for log10(lr), as in HW3's round_hparams."""
    x = np.array(x, dtype=float)
    return np.array([round(x[0]), round(x[1]), round(x[2], 3), round(x[3])])


def n_params(u1, u2):
    return 784 * u1 + u1 + u1 * u2 + u2 + u2 * 10 + 10


def build(u1, u2, lr):
    from tensorflow import keras
    model = keras.Sequential([keras.Input((784,)), keras.layers.Dense(u1, activation="relu"),
                              keras.layers.Dense(u2, activation="relu"), keras.layers.Dense(10)])
    model.compile(keras.optimizers.Adam(lr), keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    return model


def train_eval(hp, epochs=MAX_EPOCHS, seed=0):
    """Train one configuration; return fitness, details and the model."""
    import tensorflow as tf
    from tensorflow import keras
    u1, u2, loglr, logb = round_hparams(hp)
    tf.keras.utils.set_random_seed(seed)
    trx, try_, vax, vay, _, _ = DATA
    model = build(int(u1), int(u2), 10 ** loglr)
    t = time.time()
    model.fit(trx, try_, batch_size=int(2 ** logb), epochs=epochs, verbose=0, validation_data=(vax, vay),
              callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=1, restore_best_weights=True)])
    _, val_acc = model.evaluate(vax, vay, verbose=0)
    size = n_params(int(u1), int(u2))
    fit = (1 - val_acc) + LAMBDA * size / MAX_PARAMS
    return fit, dict(units1=int(u1), units2=int(u2), lr=float(10 ** loglr), batch=int(2 ** logb), val_acc=float(val_acc),
                     params=size, fitness=float(fit), train_s=time.time() - t), model


def finish(method, seed, best_hp, n_evals, wall):
    """Retrain the best configuration, test it, time inference and save weights for the probe."""
    fit, info, model = train_eval(best_hp, seed=seed)
    _, _, _, _, tex, tey = DATA
    _, test_acc = model.evaluate(tex, tey, verbose=0)
    t = time.time(); model.predict(tex, verbose=0, batch_size=10000); infer = (time.time() - t) / len(tex) * 1e6
    W = [(l.kernel.numpy().T, l.bias.numpy()) for l in model.layers]
    fname = "".join(ch if ch.isalnum() else "_" for ch in method).strip("_")
    np.savez(OUT / f"{fname}_s{seed}.npz", **{f"W{i}": w for i, (w, _) in enumerate(W)}, **{f"b{i}": b for i, (_, b) in enumerate(W)})
    row = dict(method=method, seed=seed, **info, test_acc=float(test_acc), infer_us=infer, evals=n_evals, wall_s=wall)
    print(json.dumps(row), flush=True)
    return row


def run_es(seed):
    rng = np.random.default_rng(seed)
    low, high = np.array([b[0] for b in BOUNDS], float), np.array([b[1] for b in BOUNDS], float)
    start = np.array([4, 4, rng.uniform(-4, -2), 5], float)        # HW3 style: start with the smallest network
    count = [0]
    def obj(hp):
        count[0] += 1
        return train_eval(hp, seed=seed)[0]
    t = time.time()
    _, xp, _ = es1115(obj, start, (low, high), MaxGen=BUDGET - 1, WindowSize=10, rng=rng, round_fn=round_hparams, **HW3)
    return finish("ES(1+1) 1/5", seed, xp, count[0], time.time() - t)


def run_ga(seed):
    rng = np.random.default_rng(seed)
    n_bits = [7, 7, 8, 2]
    count = [0]
    def obj(x):
        count[0] += 1
        return train_eval(x, seed=seed)[0]
    t = time.time()
    best, _, _, _ = genetic_algorithm(obj, BOUNDS, n_bits, n_iter=5, n_pop=8, r_cross=0.9, r_mut=1 / sum(n_bits), rng=rng)
    return finish("GA (binary)", seed, decode(BOUNDS, n_bits, best), count[0], time.time() - t)


def run_tuner(kind, seed):
    import keras_tuner as kt

    class Model(kt.HyperModel):
        def build(self, hp):
            u1, u2 = hp.Int("u1", 4, 128), hp.Int("u2", 4, 128)
            hp.Float("loglr", -4.0, -2.0); hp.Int("logb", 5, 8)
            return build(u1, u2, 10 ** hp.get("loglr"))

        def fit(self, hp, model, **kw):
            from tensorflow import keras
            trx, try_, vax, vay, _, _ = DATA
            model.fit(trx, try_, batch_size=2 ** hp.get("logb"), epochs=kw.get("epochs", MAX_EPOCHS), verbose=0,
                      initial_epoch=kw.get("initial_epoch", 0), validation_data=(vax, vay),
                      # keep the tuner's own callbacks: Hyperband saves checkpoints through them to resume trials
                      callbacks=list(kw.get("callbacks", [])) + [keras.callbacks.EarlyStopping("val_loss", patience=1, restore_best_weights=True)])
            _, val_acc = model.evaluate(vax, vay, verbose=0)
            return {"score": (1 - val_acc) + LAMBDA * n_params(hp.get("u1"), hp.get("u2")) / MAX_PARAMS}

    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    common = dict(objective=kt.Objective("score", "min"), seed=seed, overwrite=True,
                  directory=str(OUT / "kt"), project_name=f"{kind}_{seed}")
    if kind == "Random":
        tuner = kt.RandomSearch(Model(), max_trials=BUDGET, **common)
    elif kind == "Bayesian":
        tuner = kt.BayesianOptimization(Model(), max_trials=BUDGET, **common)
    else:
        tuner = kt.Hyperband(Model(), max_epochs=MAX_EPOCHS, factor=3, hyperband_iterations=2, **common)
    t = time.time()
    tuner.search(epochs=MAX_EPOCHS)
    n_trials = len(tuner.oracle.trials)
    b = tuner.get_best_hyperparameters(1)[0]
    return finish(f"KT {kind}", seed, [b["u1"], b["u2"], b["loglr"], b["logb"]], n_trials, time.time() - t)


def main(seeds=(0, 1, 2)):
    global DATA
    OUT.mkdir(parents=True, exist_ok=True)
    DATA = data()
    rows = []
    for seed in seeds:
        rows.append(finish("Baseline 64-64", seed, [64, 64, -3.0, 7], 1, 0.0))
        for runner in (lambda s: run_tuner("Random", s), lambda s: run_tuner("Hyperband", s),
                       lambda s: run_tuner("Bayesian", s), run_es, run_ga):
            rows.append(runner(seed))
            (OUT / "results.json").write_text(json.dumps(rows, indent=1))
    table(rows)


def table(rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    summary = df.groupby("method", sort=False).agg(
        test_acc=("test_acc", "mean"), test_sd=("test_acc", "std"), params=("params", "mean"), fitness=("fitness", "mean"),
        infer_us=("infer_us", "mean"), evals=("evals", "mean"), wall_min=("wall_s", lambda s: s.mean() / 60))
    print(summary.round(4).to_string())
    (OUT / "table.md").write_text(summary.round(4).to_markdown())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "time":
        DATA = data()
        for hp in ([64, 64, -3.0, 7], [128, 128, -3.0, 5]):
            fit, info, _ = train_eval(hp)
            print(info)
    else:
        main()
