import numpy as np


def evaluate(P, signals, initial_cash=1000.0, fee=0.03):
    """
    Back-test a trading bot on a price series.

    Args:
        P:            Price series (numpy array).
        signals:      Signal array same length as P; +1=buy, -1=sell, 0=hold.
        initial_cash: Starting USD balance.
        fee:          Transaction fee as a fraction (0.03 = 3%).

    Returns:
        Final USD value (fitness). Higher is better.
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


def make_fitness(P):
    """
    Return a fitness callable suitable for passing to an optimisation algorithm.

    Usage:
        fitness = make_fitness(P_train)
        best_params, best_score, history = fa(fitness, BOUNDS)
    """
    from bot.bot import generate_signals

    def fitness(params):
        signals = generate_signals(P, params)
        return evaluate(P, signals)

    return fitness
