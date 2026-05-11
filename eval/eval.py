import numpy as np
import pandas as pd


def evaluate(P, signals, initial_cash=1000.0, fee=0.03):
    """Back-test a signals array against a price series.

    +1 = buy (only if holding cash), -1 = sell (only if holding BTC), 0 = hold.
    Any BTC held at the end is sold at the final price (minus fee).
    Returns final USD value (higher is better).
    """
    cash = float(initial_cash)
    btc = 0.0
    holding = False

    for price, signal in zip(P, signals):
        if signal == 1 and not holding:
            btc = (cash * (1 - fee)) / price
            cash = 0.0
            holding = True
        elif signal == -1 and holding:
            cash = btc * price * (1 - fee)
            btc = 0.0
            holding = False

    if holding:
        cash = btc * P[-1] * (1 - fee)

    return cash


def make_fitness(P, generate_signals):
    """Build a fitness callable for an optimisation algorithm.

    Args:
        P: training price series (numpy array).
        generate_signals: callable(P, params) -> signals array.
    """
    def fitness(params):
        signals = generate_signals(P, params)
        return evaluate(P, signals)

    return fitness


def evaluate_per_year(params, generate_signals, P, timestamps):
    """Run the bot independently in each calendar year covered by `timestamps`.

    Each year is a fresh $1000 backtest — no cash carried over between years.
    Returns dict {year: fitness}.
    """
    years = pd.DatetimeIndex(timestamps).year.to_numpy()
    out = {}
    for y in np.unique(years):
        mask = years == y
        P_y = P[mask]
        if len(P_y) < 2:
            continue
        sig = generate_signals(P_y, params)
        out[int(y)] = evaluate(P_y, sig)
    return out
