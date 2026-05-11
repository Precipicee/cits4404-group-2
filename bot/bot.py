import numpy as np
from bot.filters import sma_filter, lma_filter, ema_filter, wma


# ──────────────────────────────────────────────────────────────────────────────
# Simple bot: SMA(d_fast) crossover SMA(d_slow). 2 parameters.
# Provided as a low-dimensional point of comparison for the composite bot.
# ──────────────────────────────────────────────────────────────────────────────
def generate_signals_simple(P, params):
    """Two-window SMA crossover. params = [d_fast, d_slow]."""
    d_fast = max(1, int(round(float(params[0]))))
    d_slow = max(1, int(round(float(params[1]))))

    fast = wma(P, d_fast, sma_filter(d_fast))
    slow = wma(P, d_slow, sma_filter(d_slow))

    diff = fast - slow
    signs = np.sign(diff)
    prev_signs = np.roll(signs, 1)
    prev_signs[0] = signs[0]

    signals = np.zeros(len(P))
    signals[(signs > 0) & (prev_signs <= 0)] = 1
    signals[(signs < 0) & (prev_signs >= 0)] = -1
    return signals


BOUNDS_SIMPLE = [(6.0, 168.0), (48.0, 720.0)]      # hourly: fast 6h-1w, slow 2d-30d
BOUNDS_SIMPLE_DAILY = [(2.0, 50.0), (10.0, 200.0)] # daily equivalents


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
# Window sizes are in units of the input series timestep — for hourly data,
# 6 -> 6h, 168 -> 1 week, 720 -> ~30 days. Use BOUNDS_DAILY for daily data.
# Weight lower bound is 0.01 (not 0) to stop the optimiser collapsing one
# composite signal to a constant zero by zeroing all three of its weights.
BOUNDS = (
    [(0.01, 1.0)] * 3      # weights HIGH
    + [(6.0, 168.0)] * 3   # window sizes HIGH (fast signal: 6h -> 1 week)
    + [(0.01, 0.99)]       # alpha HIGH
    + [(0.01, 1.0)] * 3    # weights LOW
    + [(48.0, 720.0)] * 3  # window sizes LOW  (slow signal: 2d  -> 30 days)
    + [(0.01, 0.99)]       # alpha LOW
)

BOUNDS_DAILY = (
    [(0.01, 1.0)] * 3
    + [(1.0, 100.0)] * 3
    + [(0.01, 0.99)]
    + [(0.01, 1.0)] * 3
    + [(1.0, 200.0)] * 3
    + [(0.01, 0.99)]
)


# ──────────────────────────────────────────────────────────────────────────────
# Hand-tuned "default" parameter sets — sensible trader-style guesses, no
# optimisation involved. Used as a baseline so we can ask: how much value did
# the optimisation actually add over a reasonable hand-pick?
# ──────────────────────────────────────────────────────────────────────────────

# Simple bot: 24h fast / 168h slow (1-day vs 1-week SMA crossover, classic).
DEFAULT_PARAMS_SIMPLE = [24.0, 168.0]

# Composite bot: 1-day fast vs 1-week slow, equal SMA/LMA/EMA blend on each side.
DEFAULT_PARAMS = [
    0.33, 0.33, 0.33,    # equal HIGH weights
    24.0, 24.0, 24.0,    # all HIGH windows = 1 day
    0.30,                # alpha_high
    0.33, 0.33, 0.33,    # equal LOW weights
    168.0, 168.0, 168.0, # all LOW windows = 1 week
    0.10,                # alpha_low
]
