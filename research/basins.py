"""Basin structure of neuron response landscapes, mapped with restarted (1+1)-ES (1/5th success rule).

A neuron's "high-activation set" is {z : f(decoder(z)) >= tau * f_max} in the latent space of a digit VAE.
Clean / recursively generalized neurons should have ONE connected component; superposed neurons several.
We find peaks with restarted (1+1)-ES and test connectivity between peaks with a (1+1)-ES "mountain pass" search
over piecewise-linear paths.
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from labkit import MODEL_DIR, get_trained_mlp, load_mnist  # noqa: E402

LATENT = 8
RADIUS = 3.5          # search stays inside this ball, where the VAE prior has its mass


class VAE(nn.Module):
    def __init__(self, hidden=256, latent=LATENT):
        super().__init__()
        self.enc = nn.Linear(784, hidden)
        self.mu = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)
        self.dec1 = nn.Linear(latent, hidden)
        self.dec2 = nn.Linear(hidden, 784)

    def decode(self, z):
        return torch.sigmoid(self.dec2(F.relu(self.dec1(z))))

    def forward(self, x):
        h = F.relu(self.enc(x))
        mu, logvar = self.mu(h), self.logvar(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar


def get_vae(epochs=20, seed=0):
    path = MODEL_DIR / f"vae{LATENT}_e{epochs}_s{seed}.pt"
    torch.manual_seed(seed)
    vae = VAE()
    if path.exists():
        vae.load_state_dict(torch.load(path))
        return vae.eval()
    x, _, _, _ = load_mnist()
    opt = torch.optim.Adam(vae.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), 128):
            xb = x[perm[i:i + 128]]
            rec, mu, logvar = vae(xb)
            loss = (F.binary_cross_entropy(rec, xb, reduction="sum")
                    - 0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum()) / len(xb)
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"vae epoch {ep + 1}: loss {loss.item():.1f}", flush=True)
    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(vae.state_dict(), path)
    return vae.eval()


def pre_activations(mlp, x):
    pres, h = [], x
    for i, layer in enumerate(mlp.layers):
        pre = layer(h)
        pres.append(pre)
        if i < len(mlp.layers) - 1:
            h = F.relu(pre)
    return pres


def make_fitness(vae, mlp, layer, masks):
    """masks: (T, width) bool. Target t's value = max over its unmasked units of the layer's pre-activation.
    A single neuron is a one-hot mask; a planted polysemantic unit is an OR (max) over several output digits."""
    neg = torch.where(masks, 0.0, float("-inf"))

    @torch.no_grad()
    def f(z, tid):
        out = pre_activations(mlp, vae.decode(z))[layer]
        return (out + neg[tid]).max(dim=1).values
    return f


@torch.no_grad()
def one_plus_one_es(f, tid, z0, iters, sigma0=0.5, gen=None, feasible=None):
    """Independent (1+1)-ES chains, one per row, step size adapted by the 1/5th success rule:
    log sigma += (success - 1/5) / (0.8 * sqrt(n + 1)), so sigma is stationary at a 20% success rate."""
    z, n = z0.clone(), z0.shape[1]
    fz = f(z, tid)
    log_s = torch.full((len(z),), math.log(sigma0))
    d = 0.8 * math.sqrt(n + 1)
    for _ in range(iters):
        y = z + log_s.exp()[:, None] * torch.randn(z.shape, generator=gen)
        fy = f(y, tid)
        ok = fy > fz
        if feasible is not None:
            ok &= feasible(y)
        z[ok], fz[ok] = y[ok], fy[ok]
        log_s += (ok.float() - 0.2) / d
    return z, fz, log_s.exp()


def in_ball(z):
    return z.norm(dim=1) <= RADIUS


def project(z):
    n = z.norm(dim=1, keepdim=True).clamp_min(1e-9)
    return torch.where(n > RADIUS, z * RADIUS / n, z)


@torch.no_grad()
def path_min(f, tid, pts, samples=12):
    """pts: (P, K+2, n) polyline control points. Returns the minimum of f along each polyline."""
    P, K2, n = pts.shape
    s = torch.linspace(0, 1, samples)
    seg = pts[:, :-1, None, :] * (1 - s)[None, None, :, None] + pts[:, 1:, None, :] * s[None, None, :, None]
    flat = seg.reshape(P, -1, n)
    vals = f(flat.reshape(-1, n), tid.repeat_interleave(flat.shape[1])).reshape(P, -1)
    return vals.min(dim=1).values


@torch.no_grad()
def mountain_pass(f, tid, za, zb, bends=3, iters=300, gen=None):
    """Best path between za and zb (rows): maximize the minimum activation along a polyline with `bends` free
    interior points, using (1+1)-ES with the 1/5th rule over the stacked interior points."""
    P, n = za.shape
    t = torch.linspace(0, 1, bends + 2)[1:-1]
    inner0 = (za[:, None] * (1 - t)[None, :, None] + zb[:, None] * t[None, :, None]).reshape(P, -1)

    def g(inner, tid_):
        pts = torch.cat([za[tid_][:, None], inner.reshape(len(inner), bends, n), zb[tid_][:, None]], 1)
        return path_min(f, tid[tid_], pts)

    feas = lambda inner: in_ball(inner.reshape(-1, n)).reshape(len(inner), bends).all(1)  # noqa: E731
    idx = torch.arange(P)
    straight = g(inner0, idx)
    _, best, _ = one_plus_one_es(g, idx, inner0, iters, sigma0=0.3, gen=gen, feasible=feas)
    return straight, best


@torch.no_grad()
def basins(f, n_targets, restarts=48, iters=1200, taus=(0.3, 0.5, 0.7), seed=0, dedupe=0.25, pass_iters=300, rounds=3):
    """For each target: run restarts of (1+1)-ES, then for each level tau count connected components of the
    superlevel set {f >= tau * f_max} among the peaks above that level. Two peaks are joined if a straight segment,
    or failing that a (1+1)-ES mountain-pass polyline, stays >= the level. Returns per-target dicts."""
    gen = torch.Generator().manual_seed(seed)
    tid = torch.arange(n_targets).repeat_interleave(restarts)
    z0 = project(torch.randn(len(tid), LATENT, generator=gen))
    z, fz, _ = one_plus_one_es(f, tid, z0, iters, gen=gen, feasible=in_ball)
    results = []
    for t in range(n_targets):
        zt, ft = z[tid == t], fz[tid == t]
        fmax = ft.max().item()
        order = ft.argsort(descending=True).tolist()
        reps = []
        for k in order:
            if all((zt[k] - zt[r]).norm() > dedupe for r in reps):
                reps.append(k)
        P, V = zt[reps], ft[reps]
        out = dict(fmax=fmax, peaks=P, peak_vals=V, K={}, components={})
        for tau in taus:
            level = tau * fmax
            idx = (V >= level).nonzero().squeeze(1).tolist() if fmax > 0 else []
            parent = {i: i for i in idx}
            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]; a = parent[a]
                return a
            pairs = [(i, j) for a, i in enumerate(idx) for j in idx[a + 1:]]
            if pairs:
                pts = torch.stack([torch.stack([P[i], P[j]]) for i, j in pairs])
                straight = path_min(f, torch.full((len(pairs),), t), pts, samples=24)
                for (i, j), v in zip(pairs, straight.tolist()):
                    if v >= level:
                        parent[find(i)] = find(j)
            for _ in range(rounds):
                roots = sorted({find(i) for i in idx})
                if len(roots) < 2:
                    break
                comp = {r: [i for i in idx if find(i) == r] for r in roots}
                cand = []
                for a, ra in enumerate(roots):          # closest pair of peaks between every two components
                    for rb in roots[a + 1:]:
                        dd = torch.cdist(P[comp[ra]], P[comp[rb]])
                        ia, ib = divmod(dd.argmin().item(), dd.shape[1])
                        cand.append((comp[ra][ia], comp[rb][ib]))
                _, best = mountain_pass(f, torch.full((len(cand),), t), P[[c[0] for c in cand]],
                                        P[[c[1] for c in cand]], iters=pass_iters, gen=gen)
                merged = False
                for (i, j), v in zip(cand, best.tolist()):
                    if v >= level and find(i) != find(j):
                        parent[find(i)] = find(j); merged = True
                if not merged:
                    break
            comps = {}
            for i in idx:
                comps.setdefault(find(i), []).append(i)
            out["K"][tau] = len(comps)
            out["components"][tau] = list(comps.values())
        results.append(out)
    return results


def output_masks(sets):
    m = torch.zeros(len(sets), 10, dtype=torch.bool)
    for i, s in enumerate(sets):
        m[i, list(s)] = True
    return m
