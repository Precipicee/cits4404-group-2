import numpy as np


def pad(P, N):
    # Reflect P[1:N] through P[0] (rotate 180° about the first sample) so the
    # padded series flows continuously into P[0]. The spec's `-np.flip` example
    # implicitly assumed zero-centred input; for raw price data we need the
    # 2*P[0] term to keep the padding on the same scale as the series.
    padding = 2 * P[0] - np.flip(P[1:N])
    return np.append(padding, P)


def sma_filter(N):
    return np.ones(N) / N


def lma_filter(N):
    k = np.arange(N)
    return (2 / (N + 1)) * (1 - k / N)


def ema_filter(N, alpha):
    k = np.arange(N)
    return alpha * ((1 - alpha) ** k)


def gaussian_filter(N, sigma):
    k = np.arange(N)
    w = np.exp(-k**2 / (2.0 * sigma**2))
    return w / w.sum()


def hann_filter(N):
    if N == 1:
        return np.ones(1)
    k = np.arange(N)
    w = 0.5 * (1.0 + np.cos(np.pi * k / (N - 1)))
    return w / w.sum()


def wma(P, N, kernel):
    return np.convolve(pad(P, N), kernel, 'valid')
