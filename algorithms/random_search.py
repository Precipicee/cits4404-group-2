# Random search — single-state baseline.
#
# Samples uniformly from the bounded box and keeps the best. No adaptation.
# Used to check whether the population-based algos are actually doing anything
# useful beyond "look in N random places". Spec:
#
#   "A more complete comparison could be achieved by also trying one of the
#    single-state algorithms covered in lectures (eg. direct methods/
#    stochastic/single global optimisation algorithms). In this case you would
#    need to compare the outcome on a fixed number of evaluations (as opposed
#    to, say, generations)."

import numpy as np


def random_search(fitness, bounds, n_evals=1020, seed=42):
    """Maximise `fitness` by uniform random sampling over `bounds`.

    Args:
        fitness:  callable(x) -> float, higher is better.
        bounds:   list of (low, high) tuples.
        n_evals:  total fitness evaluations. Default 1020 matches PSO/WOA/GWO
                  with n_pop=20, max_iter=50 (initial + per-iter pop evals).
        seed:     RNG seed.

    Returns:
        best_position (np.ndarray), best_score (float), history (list[float]).
    """
    rng = np.random.default_rng(seed)
    bounds = np.asarray(bounds, dtype=float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    dim = len(bounds)

    best_pos = None
    best_score = -np.inf
    history = []

    for _ in range(n_evals):
        x = rng.uniform(lo, hi, size=dim)
        s = fitness(x)
        if s > best_score:
            best_score = s
            best_pos = x.copy()
        history.append(best_score)

    return best_pos, best_score, history
