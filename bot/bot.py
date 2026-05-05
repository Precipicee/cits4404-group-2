import numpy as np
from bot.filters import sma_filter, lma_filter, ema_filter, wma


def _composite_signal(P, w1, d1, w2, d2, w3, d3, alpha):
    """Weighted blend of SMA, LMA and EMA over price series P."""
    d1 = max(1, int(round(d1)))
    d2 = max(1, int(round(d2)))
    d3 = max(1, int(round(d3)))
    alpha = float(np.clip(alpha, 0.01, 0.99))

    s1 = wma(P, d1, sma_filter(d1))
    s2 = wma(P, d2, lma_filter(d2))
    s3 = wma(P, d3, ema_filter(d3, alpha))

    total_w = abs(w1) + abs(w2) + abs(w3)
    if total_w == 0:
        total_w = 1.0

    return (abs(w1) * s1 + abs(w2) * s2 + abs(w3) * s3) / total_w


def generate_signals(P, params):
    """
    Generate buy/sell signals from a price series using a dual composite WMA crossover.

    Two composite signals are computed:
        HIGH = (w1·SMA(d1) + w2·LMA(d2) + w3·EMA(d3, alpha_h)) / sum(w1..w3)
        LOW  = (w4·SMA(d4) + w5·LMA(d5) + w6·EMA(d6, alpha_l)) / sum(w4..w6)

    A buy (+1) is issued when HIGH crosses above LOW (golden cross).
    A sell (-1) is issued when HIGH crosses below LOW (death cross).

    params: array-like of length 14
        [w1, w2, w3, d1, d2, d3, alpha_high,
         w4, w5, w6, d4, d5, d6, alpha_low]

    Returns: np.ndarray of shape (len(P),) with values in {-1, 0, +1}.
    """
    params = np.asarray(params, dtype=float)
    w1, w2, w3, d1, d2, d3, a_h = params[0:7]
    w4, w5, w6, d4, d5, d6, a_l = params[7:14]

    high = _composite_signal(P, w1, d1, w2, d2, w3, d3, a_h)
    low  = _composite_signal(P, w4, d4, w5, d5, w6, d6, a_l)

    diff = high - low
    signs = np.sign(diff)
    prev_signs = np.roll(signs, 1)
    prev_signs[0] = signs[0]  # no spurious signal at index 0

    signals = np.zeros(len(P))
    signals[(signs > 0) & (prev_signs <= 0)] = 1    # golden cross → buy
    signals[(signs < 0) & (prev_signs >= 0)] = -1   # death cross  → sell

    return signals


def get_components(P, params):
    """
    Return the HIGH and LOW composite signals for a given parameter vector.
    Useful for plotting what the bot is actually tracking.

    Returns: (high, low) — two np.ndarrays of shape (len(P),)
    """
    params = np.asarray(params, dtype=float)
    w1, w2, w3, d1, d2, d3, a_h = params[0:7]
    w4, w5, w6, d4, d5, d6, a_l = params[7:14]

    high = _composite_signal(P, w1, d1, w2, d2, w3, d3, a_h)
    low  = _composite_signal(P, w4, d4, w5, d5, w6, d6, a_l)

    return high, low


# Default optimisation bounds for the 14-dimensional parameter vector.
# [w1,w2,w3, d1,d2,d3, alpha_high, w4,w5,w6, d4,d5,d6, alpha_low]
BOUNDS = (
    [(0.0, 1.0)] * 3       # weights HIGH
    + [(1.0, 100.0)] * 3   # window sizes HIGH (fast signal, up to 100 days)
    + [(0.01, 0.99)]       # alpha HIGH
    + [(0.0, 1.0)] * 3     # weights LOW
    + [(1.0, 200.0)] * 3   # window sizes LOW (slow signal, up to 200 days)
    + [(0.01, 0.99)]       # alpha LOW
)
