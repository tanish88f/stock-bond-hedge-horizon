"""Is the hedge ratio the same at every horizon? A wild-bootstrap test that keeps volatility clustering.

If daily returns are serially uncorrelated, the hedge ratio is flat in the horizon. The null draws multiply
both returns of a day by the same random sign. That keeps each day's sizes, the stock-bond product and all
volatility clustering, and removes every serial correlation. The family-wise p-value uses the largest
absolute gap in units of its null standard deviation. The Gaussian column repeats the test with simulated
independent normal returns of the same daily covariance, which have no volatility clustering.

Writes results/horizon_test.csv. Run: python analysis/horizon_test.py  (needs the prices; about a minute)
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from hedge_horizon import HORIZONS, horizon_beta  # noqa: E402
from market_data import PAIRS, returns  # noqa: E402

REPS = 4000
SAMPLES = [("full", 0.0, 1.0), ("first half", 0.0, 0.5), ("second half", 0.5, 1.0)]


def gaps(b):
    return b[..., 1:] - b[..., :1]


def null(x, kind, rng):
    n, out = len(x), []
    root = np.linalg.cholesky(np.cov(x, rowvar=False))
    for _ in range(0, REPS, 100):
        if kind == "wild":
            y = x[None] * rng.choice([-1.0, 1.0], size=(100, n, 1))
        else:
            y = rng.standard_normal((100, n, 2)) @ root.T
        out.append(gaps(horizon_beta(y)))
    return np.concatenate(out)


def one(args):
    market, clean, label, a, b = args
    x = returns(market, clean).to_numpy()
    x = x[int(a * len(x)):int(b * len(x))]
    x = x - x.mean(axis=0)
    obs, rows = gaps(horizon_beta(x)), []
    res = {}
    for kind in ("wild", "gaussian"):
        d = null(x, kind, np.random.default_rng(7))
        sd = d.std(axis=0, ddof=1)
        family = (1 + (np.abs(d / sd).max(axis=1) >= np.abs(obs / sd).max()).sum()) / (REPS + 1)
        res[kind] = sd, (1 + (np.abs(d) >= np.abs(obs)).sum(axis=0)) / (REPS + 1), family
    for k, h in enumerate(HORIZONS[1:]):
        rows.append(dict(market=market + ("" if clean else " (bad prices kept)"), sample=label, days=len(x), h=h,
                         gap=obs[k], sd_wild=res["wild"][0][k], p_wild=res["wild"][1][k],
                         family_wild=res["wild"][2], p_gaussian=res["gaussian"][1][k],
                         family_gaussian=res["gaussian"][2]))
    return rows


def main():
    jobs = [(m, True, *s) for m in PAIRS for s in SAMPLES] + [("Japan", False, *SAMPLES[0])]
    with ThreadPoolExecutor(2) as ex:
        df = pd.DataFrame([r for part in ex.map(one, jobs) for r in part])
    df.to_csv(ROOT / "results" / "horizon_test.csv", index=False, float_format="%.5f", lineterminator="\n")
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
