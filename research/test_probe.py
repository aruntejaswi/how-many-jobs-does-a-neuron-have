"""Sanity checks for the probe on synthetic landscapes with a known number of peaks."""
import numpy as np

from probe import climb, count_jobs


def bumps(centres, width=0.25, heights=None):
    centres = np.asarray(centres, dtype=float)
    heights = np.ones(len(centres)) if heights is None else np.asarray(heights, dtype=float)
    def f(Z):
        Z = np.atleast_2d(Z)
        d2 = ((Z[:, None, :] - centres[None]) ** 2).sum(-1)
        return (heights * np.exp(-d2 / (2 * width ** 2))).max(1)
    return f


def run_case(name, f, k, expect, rho=0.5):
    bounds = (np.full(k, -1.0), np.full(k, 1.0))
    run = climb(f, bounds, R=64, MaxGen=600, seed=0)
    res = count_jobs(f, run["xp"], run["value"], tau=0.10, rho=rho)
    print(f"{name:34s} expected {expect}, found {res['n_major']} major / {res['n_all']} total jobs")
    return res["n_major"]


if __name__ == "__main__":
    k = 10
    e = np.eye(k)
    assert run_case("one bump", bumps([0.3 * e[0]]), k, 1) == 1
    assert run_case("two separated bumps", bumps([0.6 * e[0], -0.6 * e[0]]), k, 2) == 2
    assert run_case("three bumps", bumps([0.6 * e[0], -0.6 * e[0], 0.6 * e[1]]), k, 3) == 3
    # one elongated ridge is still one job (no valley along it)
    ridge = lambda Z: np.exp(-((np.atleast_2d(Z)[:, 1:] ** 2).sum(-1)) / (2 * 0.25 ** 2)) * (1 + 0.2 * np.atleast_2d(Z)[:, 0])
    assert run_case("one ridge", ridge, k, 1) == 1
    # a weak second bump (30% height) counts as a minor job, not a major one
    assert run_case("strong + weak bump", bumps([0.6 * e[0], -0.6 * e[0]], heights=[1, 0.3]), k, 1) == 1
    print("all probe sanity checks passed")
