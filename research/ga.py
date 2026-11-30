"""Binary GA ported from the EC-DL course (Assignments/HW4/HW4_BinaryGA_Rastrigin_Arun.ipynb).

Each variable has its own bounds and number of bits; tournament selection (k=3), single-point crossover,
bit-flip mutation, generational replacement. Minimizes the objective. Only change: an explicit numpy
Generator instead of the global random state, so runs are reproducible per seed.
"""
import numpy as np


def decode(bounds, n_bits, bitstring):
    decoded, start = [], 0
    for i in range(len(bounds)):
        end = start + n_bits[i]
        integer = int("".join(str(s) for s in bitstring[start:end]), 2)
        largest = 2 ** n_bits[i] - 1      # course fix (Nov 2): the all-ones string decodes to the upper bound
        decoded.append(bounds[i][0] + (integer / largest) * (bounds[i][1] - bounds[i][0]))
        start = end
    return decoded


def selection(pop, scores, rng, k=3):
    selection_ix = rng.integers(len(pop))
    for ix in rng.integers(0, len(pop), k - 1):
        if scores[ix] < scores[selection_ix]:
            selection_ix = ix
    return pop[selection_ix]


def crossover(p1, p2, r_cross, rng):
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() < r_cross:
        pt = rng.integers(1, len(p1) - 1)  # course fix (Nov 2): numpy excludes the high value
        c1 = p1[:pt] + p2[pt:]
        c2 = p2[:pt] + p1[pt:]
    return [c1, c2]


def mutation(bitstring, r_mut, rng):
    for i in range(len(bitstring)):
        if rng.random() < r_mut:
            bitstring[i] = 1 - bitstring[i]
    return bitstring


def genetic_algorithm(objective, bounds, n_bits, n_iter, n_pop, r_cross, r_mut, rng):
    """Returns best bitstring, best score, generation found, and the number of objective evaluations."""
    total_bits = sum(n_bits)
    pop = [rng.integers(0, 2, total_bits).tolist() for _ in range(n_pop)]
    best, best_eval, best_gen, evals = pop[0], float("inf"), 0, 0
    for gen in range(n_iter):
        scores = [objective(decode(bounds, n_bits, p)) for p in pop]
        evals += len(pop)
        for i in range(n_pop):
            if scores[i] < best_eval:
                best, best_eval, best_gen = pop[i], scores[i], gen
        selected = [selection(pop, scores, rng) for _ in range(n_pop)]
        children = []
        for i in range(0, n_pop, 2):
            for c in crossover(selected[i], selected[i + 1], r_cross, rng):
                mutation(c, r_mut, rng)
                children.append(c)
        pop = children
    return best, best_eval, best_gen, evals
