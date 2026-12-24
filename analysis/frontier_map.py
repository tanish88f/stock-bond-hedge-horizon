"""Two simulated references for the first figure of the paper. Needs no market data.

1. The standard deviation of the h-day hedge ratio across simulated samples, on a grid of window lengths and horizons.
2. How far one-year, one-day ratios range inside a longer span when the true ratio is constant, so that all of the
   range is estimation noise.

Both use the model of `analysis/simulation.py` (GARCH(1,1) volatility, Student-t(6) shocks) with no lead-lag term.
Writes results/frontier_map.csv and results/noise_range.csv. Run: python analysis/frontier_map.py  (under a minute)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from hedge_horizon import horizon_beta  # noqa: E402
from simulation import simulate  # noqa: E402

SIMS, SEED, STEP, YEAR = 400, 17, 63, 252
WINDOWS = (252, 317, 399, 504, 635, 800, 1008, 1260, 1588, 2000, 2520)
HORIZONS = (1, 2, 3, 5, 8, 12, 16, 20, 25, 32, 40, 50, 63, 80, 100, 126)
SPANS = (2, 3, 5, 7, 10)   # years


def main():
    x = np.stack([simulate(max(WINDOWS), np.random.default_rng([SEED, i])) for i in range(SIMS)])
    rows = []
    for w in WINDOWS:
        sd = horizon_beta(x[:, :w], HORIZONS).std(axis=0, ddof=1)
        rows += [dict(window=w, h=h, sd=s) for h, s in zip(HORIZONS, sd)]
    out = ROOT / "results"
    pd.DataFrame(rows).to_csv(out / "frontier_map.csv", index=False, float_format="%.5f", lineterminator="\n")

    # one-year, one-day ratios every quarter, then the range inside spans counted as in plots.drift
    ends = range(x.shape[1], YEAR - 1, -STEP)
    one = np.stack([horizon_beta(x[:, e - YEAR:e], (1,))[:, 0] for e in ends], axis=1)
    rows = []
    for years in SPANS:
        k = 4 * years - 3
        spans = np.stack([np.ptp(one[:, i:i + k], axis=1) for i in range(one.shape[1] - k + 1)], axis=1)
        d = np.median(spans, axis=1)
        lo, mid, hi = np.percentile(d, [5, 50, 95])
        rows.append(dict(years=years, low=lo, median=mid, high=hi))
    pd.DataFrame(rows).to_csv(out / "noise_range.csv", index=False, float_format="%.5f", lineterminator="\n")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
