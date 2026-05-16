import numpy as np
from bot.filters import sma_filter, lma_filter, ema_filter, gaussian_filter, hann_filter, wma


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


# ──────────────────────────────────────────────────────────────────────────────
# MACD-style bot: 21-dimensional variant with a third composite signal that
# smooths the HIGH−LOW difference. Buy/sell when DIFF crosses SIGNAL.
# ──────────────────────────────────────────────────────────────────────────────
def generate_signals_macd(P, params):
    """
    Generate buy/sell signals using a MACD-style triple composite crossover.

    Three composite signals are computed:
        HIGH   = (w1·SMA(d1) + w2·LMA(d2) + w3·EMA(d3, alpha_h)) / sum(w1..w3)
        LOW    = (w4·SMA(d4) + w5·LMA(d5) + w6·EMA(d6, alpha_l)) / sum(w4..w6)
        SIGNAL = (w7·SMA(d7) + w8·LMA(d8) + w9·EMA(d9, alpha_s)) / sum(w7..w9)

    DIFF is computed as HIGH − LOW. The SIGNAL composite is applied to DIFF
    (not to price), yielding a smoothed line. A buy (+1) is issued when DIFF
    crosses above SIGNAL; a sell (−1) when DIFF crosses below SIGNAL.

    params: array-like of length 21
        [w1, w2, w3, d1, d2, d3, alpha_high,          (HIGH composite, 7)
         w4, w5, w6, d4, d5, d6, alpha_low,           (LOW composite, 7)
         w7, w8, w9, d7, d8, d9, alpha_signal]        (SIGNAL composite, 7)

    Returns: np.ndarray of shape (len(P),) with values in {-1, 0, +1}.
    """
    params = np.asarray(params, dtype=float)
    w1, w2, w3, d1, d2, d3, a_h = params[0:7]
    w4, w5, w6, d4, d5, d6, a_l = params[7:14]
    w7, w8, w9, d7, d8, d9, a_s = params[14:21]

    high   = _composite_signal(P, w1, d1, w2, d2, w3, d3, a_h)
    low    = _composite_signal(P, w4, d4, w5, d5, w6, d6, a_l)
    diff   = high - low

    signal = _composite_signal(diff, w7, d7, w8, d8, w9, d9, a_s)

    macd_line = diff - signal
    signs = np.sign(macd_line)
    prev_signs = np.roll(signs, 1)
    prev_signs[0] = signs[0]  # no spurious signal at index 0

    signals = np.zeros(len(P))
    signals[(signs > 0) & (prev_signs <= 0)] = 1    # DIFF crosses above SIGNAL → buy
    signals[(signs < 0) & (prev_signs >= 0)] = -1   # DIFF crosses below SIGNAL → sell

    return signals


def get_components_macd(P, params):
    """
    Return the HIGH, LOW, DIFF, and SIGNAL composite signals for a given parameter vector.
    Useful for plotting the bot's internal state.

    Returns: (high, low, diff, signal) — four np.ndarrays of shape (len(P),)
    """
    params = np.asarray(params, dtype=float)
    w1, w2, w3, d1, d2, d3, a_h = params[0:7]
    w4, w5, w6, d4, d5, d6, a_l = params[7:14]
    w7, w8, w9, d7, d8, d9, a_s = params[14:21]

    high   = _composite_signal(P, w1, d1, w2, d2, w3, d3, a_h)
    low    = _composite_signal(P, w4, d4, w5, d5, w6, d6, a_l)
    diff   = high - low
    signal = _composite_signal(diff, w7, d7, w8, d8, w9, d9, a_s)

    return high, low, diff, signal


# Default optimisation bounds for the 21-dimensional MACD parameter vector.
# [w1,w2,w3, d1,d2,d3, alpha_high, w4,w5,w6, d4,d5,d6, alpha_low,
#  w7,w8,w9, d7,d8,d9, alpha_signal]
# Hourly data: HIGH is fast (6h-1w), LOW is slow (2d-30d), SIGNAL is very fast (6h-4d).
BOUNDS_MACD = (
    [(0.01, 1.0)] * 3      # weights HIGH
    + [(6.0, 168.0)] * 3   # window sizes HIGH (fast: 6h -> 1 week)
    + [(0.01, 0.99)]       # alpha HIGH
    + [(0.01, 1.0)] * 3    # weights LOW
    + [(48.0, 720.0)] * 3  # window sizes LOW (slow: 2d -> 30 days)
    + [(0.01, 0.99)]       # alpha LOW
    + [(0.01, 1.0)] * 3    # weights SIGNAL
    + [(6.0, 96.0)] * 3    # window sizes SIGNAL (very fast: 6h -> 4 days)
    + [(0.01, 0.99)]       # alpha SIGNAL
)

BOUNDS_MACD_DAILY = (
    [(0.01, 1.0)] * 3
    + [(1.0, 100.0)] * 3
    + [(0.01, 0.99)]
    + [(0.01, 1.0)] * 3
    + [(1.0, 200.0)] * 3
    + [(0.01, 0.99)]
    + [(0.01, 1.0)] * 3
    + [(1.0, 30.0)] * 3
    + [(0.01, 0.99)]
)

# Default parameters for the 21-D MACD bot: equal weight blend, sensible windows.
# HIGH: 1-day windows (like composite bot's fast signal).
# LOW: 1-week windows (like composite bot's slow signal).
# SIGNAL: 2-day windows (conventional MACD signal line is faster than inputs).
DEFAULT_PARAMS_MACD = [
    0.33, 0.33, 0.33,      # equal HIGH weights
    24.0, 24.0, 24.0,      # all HIGH windows = 1 day
    0.30,                  # alpha_high
    0.33, 0.33, 0.33,      # equal LOW weights
    168.0, 168.0, 168.0,   # all LOW windows = 1 week
    0.10,                  # alpha_low
    0.33, 0.33, 0.33,      # equal SIGNAL weights
    48.0, 48.0, 48.0,      # all SIGNAL windows = 2 days
    0.20,                  # alpha_signal
]


# ──────────────────────────────────────────────────────────────────────────────
# Design 2: Gaussian Composite bot (14-D)
# Same crossover architecture as the original composite, but EMA is replaced
# by a Gaussian kernel.  The sigma parameter controls bell-curve sharpness
# independently of the window length, giving the optimiser a separation between
# "how far back to look" (N) and "how sharply to weight recent samples" (sigma).
# ──────────────────────────────────────────────────────────────────────────────
def _composite_signal_gaussian(P, w1, d1, w2, d2, w3, d3, sigma):
    d1    = max(1, int(round(d1)))
    d2    = max(1, int(round(d2)))
    d3    = max(1, int(round(d3)))
    sigma = float(np.clip(sigma, 0.5, None))

    s1 = wma(P, d1, sma_filter(d1))
    s2 = wma(P, d2, lma_filter(d2))
    s3 = wma(P, d3, gaussian_filter(d3, sigma))

    total_w = abs(w1) + abs(w2) + abs(w3)
    if total_w == 0:
        total_w = 1.0
    return (abs(w1) * s1 + abs(w2) * s2 + abs(w3) * s3) / total_w


def generate_signals_gaussian(P, params):
    """
    Dual composite Gaussian crossover.

    HIGH = (w1·SMA(d1) + w2·LMA(d2) + w3·Gaussian(d3, σ_h)) / Σw
    LOW  = (w4·SMA(d4) + w5·LMA(d5) + w6·Gaussian(d6, σ_l)) / Σw

    params: array-like of length 14
        [w1, w2, w3, d1, d2, d3, sigma_h,
         w4, w5, w6, d4, d5, d6, sigma_l]
    """
    params = np.asarray(params, dtype=float)
    w1, w2, w3, d1, d2, d3, s_h = params[0:7]
    w4, w5, w6, d4, d5, d6, s_l = params[7:14]

    high = _composite_signal_gaussian(P, w1, d1, w2, d2, w3, d3, s_h)
    low  = _composite_signal_gaussian(P, w4, d4, w5, d5, w6, d6, s_l)

    diff = high - low
    signs = np.sign(diff)
    prev_signs = np.roll(signs, 1)
    prev_signs[0] = signs[0]

    signals = np.zeros(len(P))
    signals[(signs > 0) & (prev_signs <= 0)] = 1
    signals[(signs < 0) & (prev_signs >= 0)] = -1
    return signals


def get_components_gaussian(P, params):
    params = np.asarray(params, dtype=float)
    w1, w2, w3, d1, d2, d3, s_h = params[0:7]
    w4, w5, w6, d4, d5, d6, s_l = params[7:14]
    high = _composite_signal_gaussian(P, w1, d1, w2, d2, w3, d3, s_h)
    low  = _composite_signal_gaussian(P, w4, d4, w5, d5, w6, d6, s_l)
    return high, low


BOUNDS_GAUSSIAN = (
    [(0.01, 1.0)] * 3       # weights HIGH
    + [(6.0, 168.0)] * 3    # window sizes HIGH (6h → 1 week)
    + [(1.0, 50.0)]         # sigma HIGH
    + [(0.01, 1.0)] * 3     # weights LOW
    + [(48.0, 720.0)] * 3   # window sizes LOW  (2d → 30 days)
    + [(1.0, 50.0)]         # sigma LOW
)

BOUNDS_GAUSSIAN_DAILY = (
    [(0.01, 1.0)] * 3
    + [(1.0, 100.0)] * 3
    + [(0.5, 30.0)]
    + [(0.01, 1.0)] * 3
    + [(1.0, 200.0)] * 3
    + [(0.5, 30.0)]
)

DEFAULT_PARAMS_GAUSSIAN = [
    0.33, 0.33, 0.33,      # equal HIGH weights
    24.0, 24.0, 24.0,      # all HIGH windows = 1 day
    5.0,                   # sigma_high  (moderate sharpness)
    0.33, 0.33, 0.33,      # equal LOW weights
    168.0, 168.0, 168.0,   # all LOW windows = 1 week
    20.0,                  # sigma_low   (broader smoothing)
]


# ──────────────────────────────────────────────────────────────────────────────
# Design 3: Four-Kernel Composite bot (18-D)
# Adds a Hann (raised-cosine) window as a fourth kernel alongside SMA, LMA and
# Gaussian.  Hann has excellent spectral-leakage properties (low sidelobes),
# extracting a cleaner frequency band than SMA's sinc-shaped rolloff, and gives
# the optimiser a qualitatively different "frequency-purity" option to contrast
# with Gaussian's "time-localisation" optimality.
# ──────────────────────────────────────────────────────────────────────────────
def _composite_signal_4kernel(P, w1, d1, w2, d2, w3, d3, sigma, w4, d4):
    d1    = max(1, int(round(d1)))
    d2    = max(1, int(round(d2)))
    d3    = max(1, int(round(d3)))
    d4    = max(1, int(round(d4)))
    sigma = float(np.clip(sigma, 0.5, None))

    s1 = wma(P, d1, sma_filter(d1))
    s2 = wma(P, d2, lma_filter(d2))
    s3 = wma(P, d3, gaussian_filter(d3, sigma))
    s4 = wma(P, d4, hann_filter(d4))

    total_w = abs(w1) + abs(w2) + abs(w3) + abs(w4)
    if total_w == 0:
        total_w = 1.0
    return (abs(w1) * s1 + abs(w2) * s2 + abs(w3) * s3 + abs(w4) * s4) / total_w


def generate_signals_4kernel(P, params):
    """
    Dual composite four-kernel crossover.

    HIGH = (w1·SMA(d1) + w2·LMA(d2) + w3·Gaussian(d3,σ_h) + w4·Hann(d4)) / Σw
    LOW  = (w5·SMA(d5) + w6·LMA(d6) + w7·Gaussian(d7,σ_l) + w8·Hann(d8)) / Σw

    params: array-like of length 18
        [w1, w2, w3, w4, d1, d2, d3, d4, sigma_h,
         w5, w6, w7, w8, d5, d6, d7, d8, sigma_l]
    """
    params = np.asarray(params, dtype=float)
    w1, w2, w3, w4     = params[0:4]
    d1, d2, d3, d4     = params[4:8]
    s_h                = params[8]
    w5, w6, w7, w8     = params[9:13]
    d5, d6, d7, d8     = params[13:17]
    s_l                = params[17]

    high = _composite_signal_4kernel(P, w1, d1, w2, d2, w3, d3, s_h, w4, d4)
    low  = _composite_signal_4kernel(P, w5, d5, w6, d6, w7, d7, s_l, w8, d8)

    diff = high - low
    signs = np.sign(diff)
    prev_signs = np.roll(signs, 1)
    prev_signs[0] = signs[0]

    signals = np.zeros(len(P))
    signals[(signs > 0) & (prev_signs <= 0)] = 1
    signals[(signs < 0) & (prev_signs >= 0)] = -1
    return signals


def get_components_4kernel(P, params):
    params = np.asarray(params, dtype=float)
    w1, w2, w3, w4 = params[0:4]
    d1, d2, d3, d4 = params[4:8]
    s_h            = params[8]
    w5, w6, w7, w8 = params[9:13]
    d5, d6, d7, d8 = params[13:17]
    s_l            = params[17]
    high = _composite_signal_4kernel(P, w1, d1, w2, d2, w3, d3, s_h, w4, d4)
    low  = _composite_signal_4kernel(P, w5, d5, w6, d6, w7, d7, s_l, w8, d8)
    return high, low


BOUNDS_4KERNEL = (
    [(0.01, 1.0)] * 4       # weights HIGH (SMA, LMA, Gaussian, Hann)
    + [(6.0, 168.0)] * 4    # window sizes HIGH (6h → 1 week)
    + [(1.0, 50.0)]         # sigma HIGH
    + [(0.01, 1.0)] * 4     # weights LOW  (SMA, LMA, Gaussian, Hann)
    + [(48.0, 720.0)] * 4   # window sizes LOW  (2d → 30 days)
    + [(1.0, 50.0)]         # sigma LOW
)

BOUNDS_4KERNEL_DAILY = (
    [(0.01, 1.0)] * 4
    + [(1.0, 100.0)] * 4
    + [(0.5, 30.0)]
    + [(0.01, 1.0)] * 4
    + [(1.0, 200.0)] * 4
    + [(0.5, 30.0)]
)

DEFAULT_PARAMS_4KERNEL = [
    0.25, 0.25, 0.25, 0.25,        # equal HIGH weights (SMA, LMA, Gaussian, Hann)
    24.0, 24.0, 24.0, 24.0,        # all HIGH windows = 1 day
    5.0,                           # sigma_high
    0.25, 0.25, 0.25, 0.25,        # equal LOW weights
    168.0, 168.0, 168.0, 168.0,    # all LOW windows = 1 week
    20.0,                          # sigma_low
]
