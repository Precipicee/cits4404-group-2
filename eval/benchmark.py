"""Timing benchmark for all optimisation algorithms.

Measures wall time and fitness-evaluation count for each (algorithm × bot)
combination at the same budget used in the main experiment.

Run from the project root:
    python -m eval.benchmark
"""
import os
import sys
import time

# When run as a script, Python adds the eval/ directory to sys.path, which
# makes eval.py shadow the eval package. Remove it and add the project root.
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p) != _here]
if _root not in sys.path:
    sys.path.insert(0, _root)

import numpy as np

from algorithms.fa import fa
from algorithms.gwo import gwo
from algorithms.pso import pso
from algorithms.random_search import random_search
from algorithms.woa import woa
from bot.bot import (
    BOUNDS as BOUNDS_COMPOSITE,
    BOUNDS_SIMPLE,
    generate_signals as composite_signals,
    generate_signals_simple as simple_signals,
)
from eval.eval import make_fitness
from preprocessing import load_hourly

N_POP    = 20
MAX_ITER = 50
N_SEEDS  = 3
SEEDS    = list(range(N_SEEDS))
BUDGET   = N_POP * (MAX_ITER + 1)   # 1020 — nominal evals for PSO/WOA/GWO/RS

BOTS = [
    ("simple (2-D)",     simple_signals,    BOUNDS_SIMPLE),
    ("composite (14-D)", composite_signals, BOUNDS_COMPOSITE),
]

ALGOS = ["PSO", "FA", "WOA", "GWO", "RandomSearch"]


def _run(algo, fitness, bounds, seed):
    if algo == "PSO":
        return pso(fitness, bounds, n_particles=N_POP, max_iter=MAX_ITER,
                   seed=seed, verbose=False)
    if algo == "FA":
        return fa(fitness, bounds, n_fireflies=N_POP, max_iter=MAX_ITER,
                  seed=seed, verbose=False)
    if algo == "WOA":
        return woa(fitness, bounds, n_whales=N_POP, max_iter=MAX_ITER, seed=seed)
    if algo == "GWO":
        return gwo(fitness, bounds, n_wolves=N_POP, max_iter=MAX_ITER, seed=seed)
    if algo == "RandomSearch":
        return random_search(fitness, bounds, n_evals=BUDGET, seed=seed)
    raise ValueError(algo)


def _counted(base_fitness):
    """Wrap a fitness callable to count calls and accumulate time inside it."""
    state = {"n": 0, "s": 0.0}

    def fn(params):
        t = time.perf_counter()
        v = base_fitness(params)
        state["s"] += time.perf_counter() - t
        state["n"] += 1
        return v

    return fn, state


def benchmark():
    print("Loading data … ", end="", flush=True)
    P_train, _, _ = load_hourly(data_path="data")
    print(f"train: {len(P_train):,} hours")
    print(
        f"Budget: n_pop={N_POP}  max_iter={MAX_ITER}  n_seeds={N_SEEDS}"
        f"  →  {BUDGET} nominal evals/seed\n"
    )

    # ── Collect results ────────────────────────────────────────────────────
    rows = []   # (algo, bot_name, per_seed_s, avg_evals, us_per_eval, overhead_s)

    for bot_name, gen_signals, bounds in BOTS:
        print(f"Running {bot_name} …")
        base = make_fitness(P_train, gen_signals)

        for algo in ALGOS:
            print(f"  {algo:<13}", end="", flush=True)
            wall_s = 0.0
            n_evals = 0
            eval_s  = 0.0

            for seed in SEEDS:
                fn, state = _counted(base)
                t0 = time.perf_counter()
                _run(algo, fn, bounds, seed)
                wall_s  += time.perf_counter() - t0
                n_evals += state["n"]
                eval_s  += state["s"]

            per_seed  = wall_s  / N_SEEDS
            avg_evals = n_evals / N_SEEDS
            us_per    = eval_s  / n_evals * 1e6 if n_evals else 0.0
            overhead  = (wall_s - eval_s) / N_SEEDS

            rows.append((algo, bot_name, per_seed, avg_evals, us_per, overhead))
            print(f"  {per_seed:.1f}s/seed")

        print()

    # ── Results table ──────────────────────────────────────────────────────
    W = "{:<13}  {:<18}  {:>12}  {:>14}  {:>10}  {:>13}"
    hdr = W.format("Algorithm", "Bot",
                   "Per seed (s)", "Evals / seed", "μs / eval", "Overhead (s)")
    sep = "─" * len(hdr)

    print(sep)
    print(hdr)
    print(sep)

    for i, (algo, bot, per_seed, avg_evals, us_per, overhead) in enumerate(rows):
        ratio     = avg_evals / BUDGET
        evals_str = f"{avg_evals:.0f}"
        note      = f"  ← ×{ratio:.1f} budget" if ratio > 1.4 else ""
        print(
            W.format(algo, bot, f"{per_seed:.2f}",
                     evals_str, f"{us_per:.1f}", f"{overhead:.4f}") + note
        )
        # Separator between bots
        if algo == "RandomSearch" and i < len(rows) - 1:
            print(sep)

    print(sep)

    # ── Projection for the full experiment ─────────────────────────────────
    # Main notebook: 5 seeds × 5 algos × 2 bots (sections 4 & 5)
    main_s = sum(per_seed * 5 for _, _, per_seed, _, _, _ in rows)
    print(f"\nProjected main experiment (5 seeds × 5 algos × 2 bots):"
          f"  {main_s:.0f} s  ({main_s / 60:.1f} min)\n")

    slow = [
        (algo, bot, per_seed * 5)
        for algo, bot, per_seed, _, _, _ in rows
        if per_seed * 5 > 20
    ]
    if slow:
        print("Slowest runs (> 20 s for 5 seeds):")
        for algo, bot, est in sorted(slow, key=lambda x: -x[2]):
            print(f"  {algo:<13}  {bot:<18}  {est:.0f} s")


if __name__ == "__main__":
    benchmark()
