"""Horizon-h stock-bond hedge ratios from a window of daily returns, with a rule for when to report one.

The hedge ratio for an h-day holding period is the regression coefficient of the h-day stock return on the
h-day bond return. With daily autocovariances G(l) it equals S_h[E,R] / S_h[R,R], where

    S_h = G(0) + sum_{0<l<h} (1 - l/h) (G(l) + G(l)').

`horizon_beta` estimates it. `block_bootstrap` attaches a standard error. `reportable` applies the rule:
at least 10 non-overlapping h-day blocks, and twice the standard error at most 0.75.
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


def predictability(x):
    """Largest canonical correlation between yesterday's and today's returns (columns of x, demeaned)."""
    x = np.asarray(x, float) - np.mean(x, axis=0)
    past, now = np.linalg.qr(x[:-1])[0], np.linalg.qr(x[1:])[0]
    return float(np.linalg.norm(past.T @ now, 2))


def horizon_limits(rho, h, grid=4001):
    """Minimum and maximum of Re F_h(z) = 1 + 2 sum_{0<k<h} (1 - k/h) Re z^k over |z| = rho."""
    z = rho * np.exp(1j * np.linspace(0, np.pi, grid))
    total, power = np.ones(grid), np.ones(grid, dtype=complex)
    for k in range(1, h):
        power = power * z
        total += 2 * (1 - k / h) * power.real
    return float(total.min()), float(total.max())


def gap_bound(rho, ratio, h=None):
    """Largest |beta_h - beta_1| a first-order model with predictability `rho` allows; `ratio` is sigma_u/sigma_b.
    With h=None the long-run ratio."""
    if h is None:
        return ratio * 2 * rho / (1 - rho**2)
    m, big = horizon_limits(rho, h)
    return ratio * (big - m) / (2 * np.sqrt(big * m))
