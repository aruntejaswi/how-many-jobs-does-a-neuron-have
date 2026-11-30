"""The region probe: how many separate jobs (peaks) does a neuron have?

1. Search space: the first k principal components of MNIST, so every candidate decodes to a digit-like image.
2. Climb: R independent ES(1+1) 1/5 chains (es1115_batched) maximize the neuron's pre-activation.
3. Merge: two peaks belong to the same job unless the straight path between them dips into a valley
   deeper than tau (relative to the lower peak). This is the hill-valley test from multimodal EC
   (Maree et al., 2018), used here to count a neuron's jobs.
"""
import numpy as np

from es1115 import HW3, es1115_batched


class PCASpace:
    """Digit-like search space: x = clip(mean + U z, 0, 1) with z bounded to +-3 standard deviations."""

    def __init__(self, train_x, k=40, n_sd=3.0, ball_quantile=0.95):
        X = np.asarray(train_x, dtype=np.float64)
        self.mean = X.mean(0)
        _, s, Vt = np.linalg.svd(X - self.mean, full_matrices=False)
        self.U = Vt[:k].T                                   # (784, k)
        self.sd = s[:k] / np.sqrt(len(X) - 1)
        self.bounds = (-n_sd * self.sd, n_sd * self.sd)
        self.k = k
        # Optional realism constraint: keep z inside the ellipsoid that holds `ball_quantile` of real digits.
        # The box's corners lie about twice as far out as real data in 40 dimensions.
        maha = np.sqrt((((X - self.mean) @ self.U / self.sd) ** 2).sum(1))
        self.radius = float(np.quantile(maha, ball_quantile)) if ball_quantile else None

    def project(self, Z):
        Z = np.atleast_2d(Z)
        if self.radius is None:
            return Z
        r = np.sqrt(((Z / self.sd) ** 2).sum(1, keepdims=True))
        return Z * np.minimum(1.0, self.radius / np.maximum(r, 1e-12))

    def decode(self, Z):
        return np.clip(self.mean + self.project(Z) @ self.U.T, 0.0, 1.0)

    def encode(self, X):
        return (np.atleast_2d(X) - self.mean) @ self.U


def mlp_preactivation(weights, layer, neuron):
    """weights: list of (W (out, in), b (out,)) for a ReLU MLP. Returns f(X (B, 784)) -> (B,) pre-activation."""
    def f(X):
        h = np.asarray(X, dtype=np.float64)
        for l, (W, b) in enumerate(weights):
            if l == layer:
                return h @ W[neuron] + b[neuron]
            h = np.maximum(h @ W.T + b, 0.0)
        raise ValueError("layer out of range")
    return f


def climb(fz, bounds, R=64, MaxGen=600, WindowSize=20, preset=HW3, seed=0, log_every=None):
    """Maximize fz over the box with R independent chains from uniform random starts."""
    low, high = bounds
    rng0 = np.random.default_rng(seed)
    starts = rng0.uniform(low, high, (R, len(low)))
    rngs = [np.random.default_rng([seed, r]) for r in range(R)]
    out = es1115_batched(lambda Z: -fz(Z), starts, bounds, MaxGen, WindowSize, rngs=rngs,
                         log_every=log_every, **preset)
    out["value"] = -out["p_val"]
    out["starts"] = starts
    return out


def valley_depth(fz, za, zb, fa, fb, n=48):
    """Relative depth of the deepest dip on the straight path from za to zb (0 = no valley)."""
    t = np.linspace(0, 1, n + 2)[1:-1, None]
    vals = fz(za + t * (zb - za))
    lower = min(fa, fb)
    return max(0.0, (lower - vals.min()) / max(lower, 1e-12))


def pass_depth(fz, za, zb, fa, fb, bounds, n=24, MaxGen=150, seed=0, project=None):
    """Relative valley depth along the best two-segment path za -> w -> zb, with the waypoint w found by
    ES(1+1) 1/5. A straight line can dip between two peaks of one job; a bent path over the pass may not."""
    from es1115 import es1115
    t = np.linspace(0, 1, n + 2)[1:-1, None]
    proj = project or (lambda Z: Z)
    lower = max(min(fa, fb), 1e-12)

    def path_min(w):
        w = proj(w)[0]
        return min(fz(za + t * (w - za)).min(), fz(w + t * (zb - w)).min())

    w0 = (za + zb) / 2
    best, w, _ = es1115(lambda w: -path_min(w), w0, bounds, MaxGen, 10, rng=np.random.default_rng(seed), **HW3)
    return max(0.0, (lower + best) / lower)        # best = -(highest achievable path minimum)


def count_jobs(fz, Z, values, tau=0.10, rho=0.5, compare_with=3, bend=None):
    """bend: optional dict(bounds=..., project=...) to retry failed straight-line tests over a bent path."""
    """Group peaks into jobs with the hill-valley test.

    Peaks are visited from best to worst. A peak joins the first job for which the path to one of that
    job's best `compare_with` members has no valley deeper than tau; otherwise it starts a new job.
    Only peaks with a positive value (the neuron actually fires) are used. A job is *major* if its best
    peak reaches at least rho times the overall best.
    """
    order = [i for i in np.argsort(-values) if values[i] > 0]
    jobs = []

    def same(i, m):
        if valley_depth(fz, Z[i], Z[m], values[i], values[m]) < tau:
            return True
        return bend is not None and pass_depth(fz, Z[i], Z[m], values[i], values[m], bend["bounds"],
                                               project=bend.get("project"), seed=int(i * 1000 + m)) < tau

    for i in order:
        for job in jobs:
            if any(same(i, m) for m in job["members"][:compare_with]):
                job["members"].append(i)
                break
        else:
            jobs.append({"members": [i]})
    best = values[order[0]] if order else 0.0
    for job in jobs:
        job["peak"] = job["members"][0]
        job["value"] = float(values[job["peak"]])
        job["major"] = job["value"] >= rho * best
    return {"jobs": jobs, "n_major": sum(j["major"] for j in jobs), "n_all": len(jobs),
            "best": float(best), "fires": bool(order)}


def probe_neuron(weights, layer, neuron, space, R=64, MaxGen=600, WindowSize=20, preset=HW3, seed=0,
                 tau=0.10, rho=0.5):
    f_img = mlp_preactivation(weights, layer, neuron)
    fz = lambda Z: f_img(space.decode(Z))
    run = climb(fz, space.bounds, R=R, MaxGen=MaxGen, WindowSize=WindowSize, preset=preset, seed=seed)
    peaks = space.project(run["xp"])                    # where the images actually are
    result = count_jobs(fz, peaks, run["value"], tau=tau, rho=rho)
    result.update(peaks=peaks, values=run["value"], fz=fz)
    return result
