"""Does the probe recover planted job counts? Compares the ES(1+1) 1/5 probe with three baselines.

Methods, all on the planted layer-1 neurons of runs/planted/seed*.npz:
  es       multi-start ES(1+1) 1/5 + hill-valley merging (probe.py)
  grad     multi-start gradient ascent in the same space and budget + the same hill-valley merging
  label    digit classes whose mean activation is >= 50% of the favourite's (the Station 1 count)
  cluster  k-means on the neuron's top-100 activating test images, k chosen by silhouette (1 if weak)
Each job's peak image is also labelled by an independent network (the labs' PyTorch model), to check that
a planted {0, 7} neuron's two jobs look like a 0 and a 7.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from labkit import get_trained_mlp, load_mnist  # noqa: E402
from planted import OUT as PLANTED, load_weights  # noqa: E402
from probe import PCASpace, climb, count_jobs, mlp_preactivation  # noqa: E402

TAUS, RHOS = (0.05, 0.10, 0.20), (0.3, 0.5, 0.7)
R, GENS = 64, 800


def input_grad(weights, layer, neuron, X):
    """d pre-activation / d input for a batch, by backprop through the ReLU masks."""
    hs, h = [], X
    for l, (W, b) in enumerate(weights[:layer]):
        pre = h @ W.T + b
        hs.append(pre > 0)
        h = np.maximum(pre, 0)
    g = np.tile(weights[layer][0][neuron], (len(X), 1))
    for l in range(layer - 1, -1, -1):
        g = (g * hs[l]) @ weights[l][0]
    return g


def grad_climb(weights, layer, neuron, space, seed, steps=GENS, lr=0.05):
    """Projected Adam ascent from the same kind of random starts, with the same number of steps as ES."""
    low, high = space.bounds
    Z = np.random.default_rng(seed).uniform(low, high, (R, space.k))
    m = np.zeros_like(Z); v = np.zeros_like(Z)
    for t in range(1, steps + 1):
        Zp = space.project(Z)
        raw = space.mean + Zp @ space.U.T
        inside = (raw > 0) & (raw < 1)                       # clip passes gradient only inside [0, 1]
        g = ((input_grad(weights, layer, neuron, np.clip(raw, 0, 1)) * inside) @ space.U) * space.sd  # per-sd units
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        Z = np.clip(Z + lr * space.sd * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8), low, high)
    Zp = space.project(Z)
    f = mlp_preactivation(weights, layer, neuron)
    return Zp, f(space.decode(Zp))


def label_count(acts, y):
    prof = np.array([acts[y == c].mean() for c in range(10)])
    return int((prof >= 0.5 * prof.max()).sum()) if prof.max() > 0 else 0


def cluster_count(acts, X, kmax=5, min_sil=0.15):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    top = X[np.argsort(-acts)[:100]]
    best_k, best_s = 1, min_sil
    for k in range(2, kmax + 1):
        lab = KMeans(k, n_init=5, random_state=0).fit_predict(top)
        s = silhouette_score(top, lab)
        if s > best_s:
            best_k, best_s = k, s
    return best_k


def main():
    import torch
    trx, try_, tex, tey = (a.numpy() for a in load_mnist())
    space = PCASpace(trx, k=40, ball_quantile=0.95)
    judge = get_trained_mlp()
    rows = []
    for path in sorted(PLANTED.glob("seed*.npz")):
        meta = json.loads(path.with_suffix(".json").read_text())
        weights = load_weights(path)
        h = np.maximum(tex @ weights[0][0].T + weights[0][1], 0)
        acts1 = np.maximum(h @ weights[1][0].T + weights[1][1], 0)
        for s in meta["sets"]:
            n, seed = s["neuron"], meta["seed"]
            f_img = mlp_preactivation(weights, 1, n)
            fz = lambda Z: f_img(space.decode(Z))
            run = climb(fz, space.bounds, R=R, MaxGen=GENS, seed=seed * 100 + n)
            es_peaks, es_vals = space.project(run["xp"]), run["value"]
            g_peaks, g_vals = grad_climb(weights, 1, n, space, seed * 100 + n)
            row = {"seed": seed, "neuron": n, "kind": s["kind"], "digits": s["digits"], "truth": len(s["digits"]),
                   "fires_correctly": s["fires_correctly"],
                   "label": label_count(acts1[:, n], tey), "cluster": cluster_count(acts1[:, n], tex)}
            bend = dict(bounds=space.bounds, project=space.project)
            for name, P, V, bd in (("es", es_peaks, es_vals, None), ("grad", g_peaks, g_vals, None),
                                   ("esb", es_peaks, es_vals, bend), ("gradb", g_peaks, g_vals, bend)):
                for tau in TAUS:
                    res = count_jobs(fz, P, V, tau=tau, rho=0.3, bend=bd)
                    for rho in RHOS:
                        row[f"{name}_t{tau}_r{rho}"] = sum(j["value"] >= rho * res["best"] for j in res["jobs"])
                res = count_jobs(fz, P, V, tau=0.10, rho=0.5, bend=bd)
                with torch.no_grad():
                    imgs = torch.tensor(space.decode(P[[j["peak"] for j in res["jobs"] if j["major"]]]), dtype=torch.float32)
                    row[f"{name}_job_digits"] = judge(imgs).argmax(1).tolist()
                row[f"{name}_best"] = float(V.max())
            rows.append(row)
            print(f"seed {seed} n{n:2d} {s['kind']:7s} {str(s['digits']):10s} truth {row['truth']} | "
                  f"es {row['es_t0.1_r0.5']} {row['es_job_digits']} | es+bend {row['esb_t0.1_r0.5']} {row['esb_job_digits']} | grad {row['grad_t0.1_r0.5']} {row['grad_job_digits']} | "
                  f"label {row['label']} | cluster {row['cluster']}", flush=True)
    out = HERE / "runs" / "validation.json"
    out.write_text(json.dumps(rows, indent=1))
    summarize(rows)


def summarize(rows):
    print("\nExact-count accuracy on planted neurons (tau 0.10, rho 0.5), by kind:")
    kinds = ["single", "pair", "triple", "related"]
    cols = [("ES probe", "es_t0.1_r0.5"), ("ES + bent path", "esb_t0.1_r0.5"), ("Gradient", "grad_t0.1_r0.5"),
            ("Gradient + bent", "gradb_t0.1_r0.5"), ("Label count", "label"), ("Top-100 clusters", "cluster")]
    print(f"{'method':18s}" + "".join(f"{k:>10s}" for k in kinds[:3]) + f"{'overall':>10s}")
    for name, key in cols:
        accs = [np.mean([r[key] == r["truth"] for r in rows if r["kind"] == k]) for k in kinds[:3]]
        allr = [r for r in rows if r["kind"] != "related"]
        print(f"{name:18s}" + "".join(f"{a:10.0%}" for a in accs) + f"{np.mean([r[key] == r['truth'] for r in allr]):10.0%}")


if __name__ == "__main__":
    main()
