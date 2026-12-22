"""Horizon-h stock-bond hedge ratios from a window of daily returns, with a rule for when to report one.

The hedge ratio for an h-day holding period is the regression coefficient of the h-day stock return on the
h-day bond return. With daily autocovariances G(l) it equals S_h[E,R] / S_h[R,R], where

    S_h = G(0) + sum_{0<l<h} (1 - l/h) (G(l) + G(l)').

`horizon_beta` estimates it. `block_bootstrap` attaches a standard error. `reportable` applies the rule:
at least 10 non-overlapping h-day blocks, and a minimum detectable gap (two standard errors) of at most 0.75.
"""
from __future__ import annotations

import numpy as np

HORIZONS = (1, 20, 60, 126)
BLOCK = 21
MIN_BLOCKS = 10
MAX_GAP = 0.75


def horizon_beta(x, horizons=HORIZONS):
    """Hedge ratios for returns `x` of shape (..., n, 2), column 0 stock and column 1 bond."""
    x = np.asarray(x, float)
    x = x - x.mean(axis=-2, keepdims=True)
    n = x.shape[-2]
    if max(horizons) > n:
        raise ValueError("a horizon is longer than the window")
    e, r = x[..., 0], x[..., 1]
    m = 2 ** int(np.ceil(np.log2(2 * n)))
    fe, fr = np.fft.rfft(e, m), np.fft.rfft(r, m)
    er = np.fft.irfft(fe * fr.conj(), m)
    rr = np.fft.irfft(fr * fr.conj(), m)
    out = np.empty(x.shape[:-2] + (len(horizons),))
    for k, h in enumerate(horizons):
        l = np.arange(1, h)
        w = 1 - l / h
        num = er[..., 0] + ((er[..., l] + er[..., -l]) * w).sum(-1)
        den = rr[..., 0] + (2 * rr[..., l] * w).sum(-1)
        out[..., k] = num / den
    return out


def block_bootstrap(x, reps=300, block=BLOCK, seed=0, horizons=HORIZONS):
    """Moving-block bootstrap draws of the hedge ratios, shape (reps, len(horizons))."""
    x = np.asarray(x, float)
    n = len(x)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(reps, -(-n // block)))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    step = max(1, 200_000 // n)
    return np.concatenate([horizon_beta(x[idx[i:i + step]], horizons) for i in range(0, reps, step)])


def reportable(n, se, horizons=HORIZONS):
    """True where a window of `n` days supports a statement about the h-day hedge ratio."""
    blocks = n / np.asarray(horizons, float)
    return (blocks >= MIN_BLOCKS) & (2 * np.asarray(se) <= MAX_GAP)
