"""Common runner: optimise on train, evaluate per-year on test, across seeds."""
import collections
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
from eval.eval import evaluate, evaluate_per_year, make_fitness


ALGORITHMS = ("PSO", "FA", "WOA", "GWO", "RandomSearch")


def buy_and_hold(P, initial_cash=1000.0, fee=0.03):
    """Baseline: buy at the first price, sell at the last (one round-trip of fees)."""
    btc = (initial_cash * (1 - fee)) / P[0]
    return btc * P[-1] * (1 - fee)


def _call_algo(name, fitness, bounds, n_pop, max_iter, seed):
    """Dispatch to the right algorithm with a uniform budget convention.

    All five algos use the same total evaluation budget where possible:
        n_pop * (max_iter + 1) — i.e. one initial population + max_iter rounds.
    FA's inner pairwise loop means it actually does more evals per iter; this
    is a known cost of FA and is reported separately in the writeup.
    """
    if name == "PSO":
        return pso(fitness, bounds, n_particles=n_pop, max_iter=max_iter,
                   seed=seed, verbose=False)
    if name == "FA":
        return fa(fitness, bounds, n_fireflies=n_pop, max_iter=max_iter,
                  seed=seed, verbose=False)
    if name == "WOA":
        return woa(fitness, bounds, n_whales=n_pop, max_iter=max_iter, seed=seed)
    if name == "GWO":
        return gwo(fitness, bounds, n_wolves=n_pop, max_iter=max_iter, seed=seed)
    if name == "RandomSearch":
        return random_search(fitness, bounds,
                             n_evals=n_pop * (max_iter + 1), seed=seed)
    raise ValueError(f"unknown algorithm: {name}")


def run_one(name, generate_signals, bounds,
            P_train, P_test, timestamps_test,
            n_pop=20, max_iter=50, seeds=(0, 1, 2)):
    """Optimise one bot/algo combo across `seeds` and return per-seed records.

    Each record contains:
        algo, seed, train_score, params, history, runtime_s,
        test_per_year (dict), test_mean, test_std.
    """
    fitness = make_fitness(P_train, generate_signals)

    records = []
    for seed in seeds:
        t0 = time.time()
        best_pos, best_score, history = _call_algo(
            name, fitness, bounds, n_pop, max_iter, seed,
        )
        runtime = time.time() - t0

        per_year = evaluate_per_year(best_pos, generate_signals,
                                     P_test, timestamps_test)
        years_arr = np.array(list(per_year.values()))

        # Trade frequency on the full test period — characterises the strategy
        # ("active trader" vs "near-buy-and-hold") independent of fitness.
        test_signals = generate_signals(P_test, best_pos)
        n_trades = int((test_signals != 0).sum())

        records.append({
            "algo":          name,
            "seed":          seed,
            "train_score":   float(best_score),
            "params":        np.asarray(best_pos),
            "history":       np.asarray(history),
            "runtime_s":     runtime,
            "test_per_year": per_year,
            "test_mean":     float(years_arr.mean()),
            "test_std":      float(years_arr.std()),
            "n_trades":      n_trades,
        })

    return records


def run_all(generate_signals, bounds,
            P_train, P_test, timestamps_test,
            n_pop=20, max_iter=50, seeds=(0, 1, 2),
            algorithms=ALGORITHMS,
            label=""):
    """Run every algorithm with the same budget and seeds against one bot."""
    if label:
        print(f"=== {label} ===")
    all_records = []
    for name in algorithms:
        print(f"--- {name} ---")
        recs = run_one(name, generate_signals, bounds,
                       P_train, P_test, timestamps_test,
                       n_pop=n_pop, max_iter=max_iter, seeds=seeds)
        for r in recs:
            print(f"  seed={r['seed']}  train=${r['train_score']:>9.2f}  "
                  f"test_mean=${r['test_mean']:>9.2f} ± {r['test_std']:>7.2f}  "
                  f"({r['runtime_s']:.1f}s)")
        all_records.extend(recs)
    return all_records


def summarise(records, label=""):
    """Group records by algo and report mean/std of train and per-year-mean test."""
    by_algo = collections.defaultdict(list)
    for r in records:
        by_algo[r["algo"]].append(r)

    if label:
        print(f"\n--- {label} ---")
    print(f"\n{'Algo':<13} {'Train mean':>12} {'Test mean':>12} "
          f"{'Test std':>10} {'Best test':>10} {'Trades':>9}")
    print("-" * 70)
    for name, recs in by_algo.items():
        train  = np.array([r["train_score"] for r in recs])
        test   = np.array([r["test_mean"]   for r in recs])
        trades = np.array([r["n_trades"]    for r in recs])
        print(f"{name:<13} {train.mean():>12.2f} {test.mean():>12.2f} "
              f"{test.std():>10.2f} {test.max():>10.2f} {trades.mean():>9.1f}")
