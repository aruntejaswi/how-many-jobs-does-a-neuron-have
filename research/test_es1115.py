"""Checks that es1115 behaves like the course code and that the batched version matches it exactly."""
import numpy as np

from es1115 import HW3, SCHWEFEL, es1115, es1115_batched


def sphere_n(x):
    return np.sum(x * x)


def rastrigin(x):
    x = np.array(x)
    return 10 * len(x) + np.sum(x ** 2) - 10 * np.sum(np.cos(2 * np.pi * x))


def test_sphere_converges():
    # course setup: 30-variable sphere in [-5, 5], target 1e-4
    n, bounds = 30, (np.full(30, -5.0), np.full(30, 5.0))
    for preset in (HW3, SCHWEFEL):
        rng = np.random.default_rng(0)
        p_val, _, g = es1115(sphere_n, rng.uniform(-5, 5, n), bounds, MaxGen=20000, WindowSize=40,
                             target=1e-4, rng=rng, **preset)
        assert p_val < 1e-4, (preset, p_val)
        print(f"sphere_n(30) {preset}: reached {p_val:.2e} in {g} generations")


def test_rastrigin_2d():
    bounds = (np.full(2, -5.0), np.full(2, 5.0))
    found = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        p_val, _, _ = es1115(rastrigin, rng.uniform(-5, 5, 2), bounds, MaxGen=10000, WindowSize=40,
                             target=1e-4, rng=rng, **SCHWEFEL)
        found += p_val < 1e-4
    print(f"rastrigin(2): solved {found}/20 runs (multimodal, so not every run finds the global minimum)")
    assert found >= 1


def test_step_size_rule():
    # on a linear slope every move that goes downhill succeeds about half the time: step size must grow
    # (bounds far enough away that the chain never reaches them, with a small initial step)
    bounds = (np.full(5, -1e30), np.full(5, 1e30))
    rng = np.random.default_rng(1)
    _, _, _, hist = es1115(lambda x: x.sum(), np.zeros(5), bounds, MaxGen=400, WindowSize=20,
                           rng=rng, log=True, stepSize_i=1e-28, c_up=1.5, c_down=0.85)
    assert hist[-1][2] > hist[0][2] * 10, "step size should grow on a linear function"
    # on a sphere near the optimum it must shrink
    rng = np.random.default_rng(2)
    _, _, _, hist = es1115(sphere_n, np.full(5, 0.01), (np.full(5, -5.0), np.full(5, 5.0)), MaxGen=400,
                           WindowSize=20, rng=rng, log=True, **HW3)
    assert hist[-1][2] < hist[0][2] / 10, "step size should shrink near a minimum"


def test_batched_matches_sequential():
    R, n = 8, 6
    bounds = (np.full(n, -3.0), np.full(n, 3.0))
    starts = np.random.default_rng(99).uniform(-3, 3, (R, n))
    seq = [es1115(rastrigin, starts[r], bounds, MaxGen=300, WindowSize=20, rng=np.random.default_rng(1000 + r),
                  **HW3) for r in range(R)]
    bat = es1115_batched(lambda X: np.array([rastrigin(x) for x in X]), starts, bounds, MaxGen=300,
                         WindowSize=20, rngs=[np.random.default_rng(1000 + r) for r in range(R)], **HW3)
    for r in range(R):
        assert np.array_equal(seq[r][1], bat["xp"][r]), r
        assert seq[r][0] == bat["p_val"][r], r
    print(f"batched == sequential for {R} chains")


if __name__ == "__main__":
    test_sphere_converges()
    test_rastrigin_2d()
    test_step_size_rule()
    test_batched_matches_sequential()
    print("all es1115 tests passed")
