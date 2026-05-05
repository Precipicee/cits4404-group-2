# Particle Swarm Optimisation (Kennedy & Eberhart, 1995).

import numpy as np


def pso(fitness, bounds, n_particles=20, max_iter=100, w=1.0, c1=2.0, c2=2.0, seed=42, verbose=True):
    """
    Maximise `fitness` over the box defined by `bounds`.

    Args:
        fitness:     callable(x: np.ndarray) -> float. Higher score is better.
        bounds:      list of (low, high) tuples, one per dimension.
        n_particles: swarm size.
        max_iter:    number of iterations.
        w:           inertia weight (Kennedy & Eberhart 1995: 1.0).
        c1:          cognitive coefficient (Kennedy & Eberhart 1995: 2.0).
        c2:          social coefficient (Kennedy & Eberhart 1995: 2.0).
        seed:        optional RNG seed for reproducibility.

    Returns:
        best_position (np.ndarray), best_score (float), history (list[float]).
    """

    rng = np.random.default_rng(seed)
    bounds = np.asarray(bounds, dtype=float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    dim = len(bounds)

    if verbose:
        print(f'Initialising {n_particles} particles in {dim}-dimensional space...')

    positions = rng.uniform(lo, hi, size=(n_particles, dim))
    velocities = np.zeros((n_particles, dim))
    scores = np.array([fitness(p) for p in positions])

    pbest_pos = positions.copy()
    pbest_scores = scores.copy()

    best_idx = np.argmax(scores)
    gbest_pos = positions[best_idx].copy()
    gbest_score = scores[best_idx]

    if verbose:
        print(f'Initial best score: ${gbest_score:.2f}  (worst: ${scores.min():.2f}  mean: ${scores.mean():.2f})')
        print(f'{"Iter":>5}  {"Best ($)":>10}  {"Improved":>10}  {"Mean ($)":>10}')
        print('-' * 45)

    history = [gbest_score]

    for iteration in range(max_iter):
        r1 = rng.random((n_particles, dim))
        r2 = rng.random((n_particles, dim))

        velocities = (w * velocities
                      + c1 * r1 * (pbest_pos - positions)
                      + c2 * r2 * (gbest_pos - positions))

        positions = np.clip(positions + velocities, lo, hi)
        scores = np.array([fitness(p) for p in positions])

        improved_mask = scores > pbest_scores
        pbest_pos[improved_mask] = positions[improved_mask].copy()
        pbest_scores[improved_mask] = scores[improved_mask]

        cur_best_idx = np.argmax(pbest_scores)
        improved = pbest_scores[cur_best_idx] > gbest_score
        if improved:
            gbest_score = pbest_scores[cur_best_idx]
            gbest_pos = pbest_pos[cur_best_idx].copy()

        history.append(gbest_score)

        if verbose:
            print(f'{iteration+1:>5}  {gbest_score:>10.2f}  {"yes" if improved else "":>10}  {scores.mean():>10.2f}')

    return gbest_pos, gbest_score, history
