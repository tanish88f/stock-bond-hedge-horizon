"""How often does a window of daily data support a statement about each hedge horizon?

Every quarter, take the trailing window, estimate the hedge ratios with a block bootstrap, and apply the
reporting rule. Writes results/windows.csv, results/coverage_by_horizon.csv and results/full_sample.csv, which also
keeps the Japanese ratios with the two bad prices left in. Run: python analysis/windows.py  (needs the prices)
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from hedge_horizon import HORIZONS, block_bootstrap, horizon_beta, reportable  # noqa: E402
from market_data import PAIRS, returns  # noqa: E402

WINDOWS, STEP, REPS = (252, 504, 1260, 2520), 63, 300


def one(args):
    market, w, end, dates, x = args
    est = horizon_beta(x)
    draws = block_bootstrap(x, REPS, seed=end)
    se = draws.std(axis=0, ddof=1)
    ok = reportable(w, se)
    return [dict(market=market, window=w, end=str(dates[-1].date()), h=h, beta=est[k], se=se[k],
                 reportable=bool(ok[k])) for k, h in enumerate(HORIZONS)]


def main():
    jobs, full = [], []
    for market in PAIRS:
        r = returns(market)
        x = r.to_numpy()
        for w in WINDOWS:
            for end in range(len(x), w - 1, -STEP):
                jobs.append((market, w, end, r.index[end - w:end], x[end - w:end]))
        d = block_bootstrap(x, 2000, seed=1)
        lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
        for k, h in enumerate(HORIZONS):
            full.append(dict(market=market, start=str(r.index[0].date()), end=str(r.index[-1].date()), days=len(x),
                             h=h, beta=horizon_beta(x)[k], se=d[:, k].std(ddof=1), lo=lo[k], hi=hi[k]))
    r = returns("Japan", clean=False)
    x = r.to_numpy()
    d = block_bootstrap(x, 2000, seed=1)
    lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
    for k, h in enumerate(HORIZONS):
        full.append(dict(market="Japan (bad prices kept)", start=str(r.index[0].date()), end=str(r.index[-1].date()),
                         days=len(x), h=h, beta=horizon_beta(x)[k], se=d[:, k].std(ddof=1), lo=lo[k], hi=hi[k]))
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "1"))) as ex:
        rows = [q for part in ex.map(one, jobs) for q in part]
    out = ROOT / "results"
    df = pd.DataFrame(rows)
    df.to_csv(out / "windows.csv", index=False, float_format="%.5f", lineterminator="\n")
    pd.DataFrame(full).to_csv(out / "full_sample.csv", index=False, float_format="%.5f", lineterminator="\n")
    g = df.groupby(["window", "h", "market"]).agg(windows=("reportable", "size"), share=("reportable", "mean"),
                                                  median_se=("se", "median")).reset_index()
    g.to_csv(out / "coverage_by_horizon.csv", index=False, float_format="%.4f", lineterminator="\n")
    print(g.pivot_table(index=["window", "h"], columns="market", values="share").round(2).to_string())
    print(g.pivot_table(index=["window", "h"], columns="market", values="median_se").round(2).to_string())
    print(pd.DataFrame(full).round(3).to_string())


if __name__ == "__main__":
    main()
