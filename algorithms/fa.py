# Firefly Algorithm (Yang, 2009).

import numpy as np

def fa(fitness, bounds, n_fireflies=20, max_iter=100, alpha=0.2, beta0=1.0, gamma=1.0, seed=42):
    """
    Maximise `fitness` over the box defined by `bounds`.

    Args:
        fitness:     callable(x: np.ndarray) -> float. Higher score is better.
        bounds:      list of (low, high) tuples, one per dimension.
        n_fireflies: population size.
        max_iter:    number of iterations.
        alpha:       randomisation parameter (Yang 2009: 0.2).
        beta0:       attractiveness at zero distance (Yang 2009: 1.0).
        gamma:       light absorption coefficient (Yang 2009: 1.0).
        seed:        optional RNG seed for reproducibility.

    Returns:
        best_firefly (np.ndarray), best_score (float), history (list[float]).
    """

    rng = np.random.default_rng(seed)
    bounds = np.asarray(bounds, dtype=float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    dim = len(bounds)

    scale = hi - lo

    fireflies = rng.uniform(lo, hi, size=(n_fireflies, dim))
    scores = np.array([fitness(f) for f in fireflies])

    best_idx = np.argmax(scores)
    best_firefly = fireflies[best_idx].copy()
    best_score = scores[best_idx]

    history = [best_score]

    for _ in range(max_iter):
        for i in range(n_fireflies):
            for j in range(n_fireflies):
                if scores[j] > scores[i]:  # firefly j is more attractive
                    r = np.sqrt(np.sum((fireflies[i] - fireflies[j]) ** 2))
                    beta = beta0 * np.exp(-gamma * r**2)
                    step = alpha * (rng.random(dim) - 0.5) * scale
                    fireflies[i] += beta * (fireflies[j] - fireflies[i]) + step
                    fireflies[i] = np.clip(fireflies[i], lo, hi)
                    scores[i] = fitness(fireflies[i])
        
        cur_best_idx = np.argmax(scores)
        if scores[cur_best_idx] > best_score:
            best_score = scores[cur_best_idx]
            best_firefly = fireflies[cur_best_idx].copy()
        
        history.append(best_score)

    return best_firefly, best_score, history