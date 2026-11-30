"""ES(1+1) with the 1/5 success rule, ported from the EC-DL course code.

`es1115` follows HW3's `es1115` (Assignments/HW3/HW3_XOR3_HPO_Arun.ipynb) line for line:
  * every WindowSize generations the step size is multiplied by c_up if more than 1/5 of the window's
    offspring succeeded, by c_down if fewer, and left alone at exactly 1/5; then the counter resets
  * the step size is a fraction of each variable's range: sigma_scaled = stepSize * (high - low)
  * offspring are clipped to the bounds (and optionally rounded, for discrete hyperparameters)
  * an offspring replaces the parent only if it is strictly better (minimization)

`es1115_batched` runs R independent chains with exactly the same semantics, evaluating the objective
for all chains in one vectorized call. Given the same per-chain random generators it returns results
identical to R sequential `es1115` runs (see test_es1115.py).
"""
import numpy as np

# Step-size presets: the user's HW3 values, and Schwefel's 0.82 from the course's ES11_15.
HW3 = dict(stepSize_i=0.2, c_up=1.5, c_down=0.85)
SCHWEFEL = dict(stepSize_i=0.2, c_up=1 / 0.82, c_down=0.82)


def es1115(objfunc, initial_parent, bounds, MaxGen, WindowSize, stepSize_i, c_up, c_down,
           round_fn=None, target=None, rng=None, log=False):
    """Minimize objfunc. bounds = (low, high) arrays. Returns p_val, xp, generations[, history]."""
    rng = np.random if rng is None else rng
    low, high = (np.asarray(b, dtype=float) for b in bounds)
    var_range = high - low                     # (x_max - x_min) of each variable
    rnd = round_fn or (lambda x: x)

    xp = rnd(np.array(initial_parent, dtype=float))
    p_val = objfunc(xp)                        # evaluate the parent
    history = [(0, p_val, stepSize_i, np.nan)]
    if target is not None and p_val < target:
        return (p_val, xp, 0, history) if log else (p_val, xp, 0)

    stepSize = stepSize_i
    successCnt = 0
    g = 0
    while g < MaxGen and (target is None or p_val >= target):
        g += 1
        if (g % WindowSize) == 0:              # update stepsize using 1/5 rule
            rate = successCnt / WindowSize
            if successCnt > (WindowSize * 0.2):
                stepSize = stepSize * c_up     # increase
            elif successCnt < (WindowSize * 0.2):
                stepSize = stepSize * c_down   # decrease
            successCnt = 0
            if log:
                history.append((g, p_val, stepSize, rate))

        sigma_scaled = stepSize * var_range                # scaled step size per variable
        xo = xp + rng.normal(0.0, sigma_scaled)            # mutate
        xo = rnd(np.clip(xo, low, high))                   # stay inside the ranges
        o_val = objfunc(xo)                                # evaluate offspring

        if o_val < p_val:                      # offspring is better: it becomes the parent
            xp = xo.copy()
            p_val = o_val
            successCnt += 1

    return (p_val, xp, g, history) if log else (p_val, xp, g)


def es1115_batched(objfunc_batch, initial_parents, bounds, MaxGen, WindowSize, stepSize_i, c_up, c_down,
                   rngs, log_every=None):
    """R independent ES(1+1) 1/5 chains. objfunc_batch maps an (R, n) array to (R,) values (minimized).

    initial_parents: (R, n). rngs: list of R numpy Generators, one per chain.
    Returns dict with p_val (R,), xp (R, n), stepSize (R,), and, if log_every, a history of
    (generation, p_val, stepSize, window success rate) arrays.
    """
    low, high = (np.asarray(b, dtype=float) for b in bounds)
    var_range = high - low
    xp = np.array(initial_parents, dtype=float)
    R = xp.shape[0]
    p_val = np.asarray(objfunc_batch(xp), dtype=float)
    stepSize = np.full(R, float(stepSize_i))
    successCnt = np.zeros(R, dtype=int)
    rate = np.full(R, np.nan)
    history = []
    for g in range(1, MaxGen + 1):
        if (g % WindowSize) == 0:
            rate = successCnt / WindowSize
            stepSize = np.where(successCnt > WindowSize * 0.2, stepSize * c_up,
                                np.where(successCnt < WindowSize * 0.2, stepSize * c_down, stepSize))
            successCnt[:] = 0
        # same draws, in the same order, as each chain's sequential run
        noise = np.stack([rngs[r].normal(0.0, stepSize[r] * var_range) for r in range(R)])
        xo = np.clip(xp + noise, low, high)
        o_val = np.asarray(objfunc_batch(xo), dtype=float)
        better = o_val < p_val
        xp[better] = xo[better]
        p_val = np.where(better, o_val, p_val)
        successCnt += better
        if log_every and (g % log_every == 0 or g == MaxGen):
            history.append((g, p_val.copy(), stepSize.copy(), np.array(rate, dtype=float)))
    return dict(p_val=p_val, xp=xp, stepSize=stepSize, history=history)
