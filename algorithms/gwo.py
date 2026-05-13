"""Grey Wolf Optimizer (Mirjalili, Mirjalili & Lewis, 2014)."""
import numpy as np


def gwo(fitness, bounds, n_wolves=20, max_iter=100, seed=42):
    """
    Maximise `fitness` over the box defined by `bounds`.

    Args:
        fitness: callable(x: np.ndarray) -> float. Higher score is better.
        bounds:  list of (low, high) tuples, one per dimension.
        n_wolves: pack size.
        max_iter: number of generations.
        seed: optional RNG seed for reproducibility.

    Returns:
        best_position (np.ndarray), best_score (float), history (list[float]).
    """
    rng = np.random.default_rng(seed)
    bounds = np.asarray(bounds, dtype=float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    dim = len(bounds)

    # 1. Initialise pack uniformly within bounds
    wolves = rng.uniform(lo, hi, size=(n_wolves, dim))
    scores = np.array([fitness(w) for w in wolves])

    # 2. Pick alpha (best), beta (2nd), delta (3rd)
    order = np.argsort(-scores)  # descending
    alpha, beta, delta = (wolves[order[k]].copy() for k in range(3))
    a_score, b_score, d_score = scores[order[0]], scores[order[1]], scores[order[2]]

    history = [a_score]

    for t in range(max_iter):
        # 'a' decreases linearly from 2 -> 0 (controls explore/exploit balance)
        # Use (t + 1) so that at the final iteration a == 0.
        a = 2.0 - 2.0 * (t + 1) / max_iter

        # 3. Update each wolf using positions of alpha, beta, delta
        for i in range(n_wolves):
            X = wolves[i]
            new_pos = np.zeros(dim)
            for leader in (alpha, beta, delta):
                r1, r2 = rng.random(dim), rng.random(dim)
                A = 2 * a * r1 - a            # eq. (3.3)
                C = 2 * r2                    # eq. (3.4)
                D = np.abs(C * leader - X)    # eq. (3.5)
                new_pos += leader - A * D     # eq. (3.6)
            wolves[i] = np.clip(new_pos / 3.0, lo, hi)  # eq. (3.7)

        # 4. Re-evaluate and refresh the top three
        scores = np.array([fitness(w) for w in wolves])
        for i, s in enumerate(scores):
            if s > a_score:
                d_score, delta = b_score, beta.copy()
                b_score, beta = a_score, alpha.copy()
                a_score, alpha = s, wolves[i].copy()
            elif s > b_score:
                d_score, delta = b_score, beta.copy()
                b_score, beta = s, wolves[i].copy()
            elif s > d_score:
                d_score, delta = s, wolves[i].copy()

        history.append(a_score)

    return alpha, a_score, history
