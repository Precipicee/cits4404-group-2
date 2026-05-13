"""Whale Optimisation Algorithm (Mirjalili & Lewis, 2016)."""
import numpy as np


def woa(fitness, bounds, n_whales=20, max_iter=100, seed=42):
    """
    Maximise `fitness` over the box defined by `bounds`.

    Args:
        fitness:   callable(x: np.ndarray) -> float. Higher score is better.
        bounds:    list of (low, high) tuples, one per dimension.
        n_whales:  population size.
        max_iter:  number of iterations.
        seed:      RNG seed for reproducibility.

    Returns:
        best_position (np.ndarray), best_score (float), history (list[float]).
    """
    rng = np.random.default_rng(seed)
    bounds = np.asarray(bounds, dtype=float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    dim = len(bounds)

    # ── 1. Initialise population uniformly within bounds ──────────────────────
    X = rng.uniform(lo, hi, size=(n_whales, dim))
    scores = np.array([fitness(x) for x in X])

    best_idx = np.argmax(scores)
    best_pos = X[best_idx].copy()
    best_score = scores[best_idx]
    history = [best_score]

    # ── 2. Main loop ──────────────────────────────────────────────────────────
    for t in range(max_iter):
        # 'a' decreases linearly 2 → 0 (controls explore/exploit balance)
        # 'a2' decreases linearly -1 → -2 (used in spiral)
        # Use (t + 1) so the final iteration hits the endpoints exactly.
        a  = 2.0 - 2.0 * (t + 1) / max_iter
        a2 = -1.0 - (t + 1) / max_iter
        X_prev = X.copy()

        for i in range(n_whales):
            r1, r2 = rng.random(), rng.random()
            A = 2 * a * r1 - a          # eq. (2.3)
            C = 2 * r2                  # eq. (2.4)
            p = rng.random()            # governs bubble-net vs. search
            b = 1.0                     # spiral shape constant
            l = (a2 - 1) * rng.random() + 1   # random in [a2, 1]

            if p < 0.5:
                if abs(A) < 1:
                    # ── Encircling prey (exploitation) ────────────────────
                    # Shrink towards best known position
                    D = np.abs(C * best_pos - X[i])     # eq. (2.1)
                    X[i] = np.clip(best_pos - A * D, lo, hi)   # eq. (2.2)
                else:
                    # ── Random search (exploration) ───────────────────────
                    # Move towards a randomly chosen whale, not the best
                    rand_idx = rng.integers(0, n_whales)
                    X_rand = X_prev[rand_idx]
                    D = np.abs(C * X_rand - X[i])       # eq. (2.7)
                    X[i] = np.clip(X_rand - A * D, lo, hi)     # eq. (2.8)
            else:
                # ── Bubble-net spiral update (exploitation) ───────────────
                D_prime = np.abs(best_pos - X[i])       # eq. (2.5)
                X[i] = np.clip(
                    D_prime * np.exp(b * l) * np.cos(2 * np.pi * l) + best_pos,
                    lo, hi
                )                                        # eq. (2.6)

        # ── 3. Evaluate and update best ───────────────────────────────────
        scores = np.array([fitness(x) for x in X])
        best_idx = np.argmax(scores)
        if scores[best_idx] > best_score:
            best_score = scores[best_idx]
            best_pos = X[best_idx].copy()

        history.append(best_score)

    return best_pos, best_score, history