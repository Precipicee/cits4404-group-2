import numpy as np


def pad(P, N):
    padding = -np.flip(P[1:N])
    return np.append(padding, P)


def sma_filter(N):
    return np.ones(N) / N


def lma_filter(N):
    k = np.arange(N)
    return (2 / (N + 1)) * (1 - k / N)


def ema_filter(N, alpha):
    k = np.arange(N)
    return alpha * ((1 - alpha) ** k)


def wma(P, N, kernel):
    return np.convolve(pad(P, N), kernel, 'valid')
