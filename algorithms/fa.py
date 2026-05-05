# Firefly Algorithm (Yang, 2009).

import numpy as np

def fa(fitness, bounds, n_fireflies=20, max_iter=100, alpha=0.2, beta0=1.0, gamma=1.0, seed=42, verbose=True):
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

    if verbose:
        print(f'Initialising {n_fireflies} fireflies in {dim}-dimensional space...')

    fireflies = rng.uniform(lo, hi, size=(n_fireflies, dim))
    scores = np.array([fitness(f) for f in fireflies])

    best_idx = np.argmax(scores)
    best_firefly = fireflies[best_idx].copy()
    best_score = scores[best_idx]

    if verbose:
        print(f'Initial best score: ${best_score:.2f}  (worst: ${scores.min():.2f}  mean: ${scores.mean():.2f})')
        print(f'{"Iter":>5}  {"Best ($)":>10}  {"Improved":>10}  {"Mean ($)":>10}')
        print('-' * 45)

    history = [best_score]

    for iteration in range(max_iter):
        moves = 0
        for i in range(n_fireflies):
            for j in range(n_fireflies):
                if scores[j] > scores[i]:  # firefly j is more attractive
                    r = np.sqrt(np.sum((fireflies[i] - fireflies[j]) ** 2))
                    beta = beta0 * np.exp(-gamma * r**2)
                    step = alpha * (rng.random(dim) - 0.5) * scale
                    fireflies[i] += beta * (fireflies[j] - fireflies[i]) + step
                    fireflies[i] = np.clip(fireflies[i], lo, hi)
                    scores[i] = fitness(fireflies[i])
                    moves += 1

        cur_best_idx = np.argmax(scores)
        improved = scores[cur_best_idx] > best_score
        if improved:
            best_score = scores[cur_best_idx]
            best_firefly = fireflies[cur_best_idx].copy()

        history.append(best_score)

        if verbose:
            print(f'{iteration+1:>5}  {best_score:>10.2f}  {"yes" if improved else "":>10}  {scores.mean():>10.2f}')

    return best_firefly, best_score, history