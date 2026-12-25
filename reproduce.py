"""Rerun the computations behind the paper and check the numbers it states.

    python reproduce.py          the simulations that take under a minute, figures, tables and checks; also the
                                 market analyses if data/prices has the Yahoo files
    python reproduce.py --slow   also the size, power and coverage simulation (about four minutes)

The prices are Yahoo Finance data and are not redistributed (pip install yfinance && python data/fetch_prices.py).
Without them the market results saved in results/ are checked against the paper. Yahoo revises adjusted prices, so a
later download can differ in the last digit.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
sys.path.insert(0, str(ROOT))
from hedge_horizon import gap_bound  # noqa: E402

MARKETS = ("US", "UK", "Germany", "Canada", "Australia", "Japan")
failed = []


def check(name, got, paper, tol):
    ok = bool(abs(got - paper) <= tol)
    print(f"{'PASS' if ok else 'FAIL'}  {name:<64s} {got:10.4f}   paper: {paper:g}")
    if not ok:
        failed.append(name)


def run(*args):
    print("\nrunning", " ".join(args), flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if subprocess.call([sys.executable, *args], cwd=ROOT, env=env, stdout=subprocess.DEVNULL):
        print("FAIL ", " ".join(args))
        failed.append(" ".join(args))


def table(name, index):
    return pd.read_csv(RES / name).set_index(index)


def bound_is_attained():
    print("\nProposition 4: a first-order model that attains the long-run limit")
    for rho in (0.1, 0.4):
        k = (1 + rho) / (1 - rho)
        s = 2 / (k + 1 / k)                                   # long-run variance of the hedging leg
        sin2 = (s - 1 / k) / (k - 1 / k)
        v = np.array([[np.sqrt(1 - sin2), -np.sqrt(sin2)], [np.sqrt(sin2), np.sqrt(1 - sin2)]])
        B = v @ np.diag([rho, -rho]) @ v.T                    # same-day covariance I, predictability rho
        P = np.linalg.solve(np.eye(2) - B, np.eye(2) + B)     # long-run covariance of that model
        check(f"long-run gap of the model, rho={rho}, sigma_u/sigma_b=1", abs(P[0, 1] / P[1, 1]),
              gap_bound(rho, 1.0), 1e-12)


def windows():
    print("\nWindows (results/coverage_by_horizon.csv, windows.csv, drift.csv)")
    cov = table("coverage_by_horizon.csv", ["window", "h", "market"])
    year = cov.loc[(252, 20)]
    check("one-year windows that support 20 days, average over markets (%)", 100 * year.share.mean(), 18, 0.5)
    check("markets where that happens in half the windows or more", int((year.share >= 0.5).sum()), 0, 0)
    check("one-year windows that support 60 or 126 days, largest share (%)",
          100 * max(cov.loc[(252, 60)].share.max(), cov.loc[(252, 126)].share.max()), 0, 0)
    check("ten-year windows that support 20 days, smallest share (%)", 100 * cov.loc[(2520, 20)].share.min(), 95, 1)
    check("markets where five years support 20 days in most windows", int((cov.loc[(1260, 20)].share > 0.5).sum()), 4, 0)
    se = cov.loc[(252, 1)].median_se
    check("one-year band, smallest half-width", 2 * se.drop("Japan").min(), 0.34, 0.005)
    check("one-year band, largest half-width outside Japan", 2 * se.drop("Japan").max(), 0.53, 0.005)
    check("one-year band, Japan", 2 * se["Japan"], 0.86, 0.005)

    w = pd.read_csv(RES / "windows.csv", parse_dates=["end"])
    us = w[(w.market == "US") & (w.window == 252) & (w.h == 1)].set_index("end").beta
    check("US one-day ratio, year to December 2020", us[us.index.strftime("%Y-%m") == "2020-12"].iloc[0], -2.4, 0.05)
    check("US one-day ratio, year to December 2022", us[us.index.strftime("%Y-%m") == "2022-12"].iloc[0], 0.4, 0.05)
    drift = table("drift.csv", "market")
    check("US range within a typical five-year span", drift.median_range_in_5_years["US"], 1.8, 0.05)
    check("five-year ranges, smallest market", drift.median_range_in_5_years.min(), 1.0, 0.05)
    check("five-year ranges, largest market", drift.median_range_in_5_years.max(), 1.9, 0.05)


def simulated():
    print("\nSimulations (results/*.json, frontier_map.csv, noise_range.csv)")
    check("five-year range from estimation noise alone", table("noise_range.csv", "years")["median"][5], 0.6, 0.05)
    f = pd.read_csv(RES / "frontier_map.csv")
    sim_sd = f[(f.window == 252) & (f.h == 1)].sd.iloc[0]
    data_sd = table("coverage_by_horizon.csv", ["window", "h", "market"]).loc[(252, 1)].median_se.median()
    check("simulated one-year standard error below the data's (%)", 100 * (1 - sim_sd / data_sd), 20, 3)
    s = json.loads((RES / "simulation.json").read_text(encoding="utf-8"))
    r = s["test"]["rejection_rate_at_5_percent"]
    check("no effect: Gaussian test rejects (%)", 100 * r["no effect, clustering"]["gaussian"], 14, 0.5)
    check("no effect: sign test rejects (%)", 100 * r["no effect, clustering"]["wild"], 5, 0.5)
    check("20-day gap 0.45: sign test finds it (%)", 100 * r["20-day gap 0.45, clustering"]["wild"], 45, 0.5)
    check("20-day gap 0.90: sign test finds it (%)", 100 * r["20-day gap 0.90, clustering"]["wild"], 92, 0.5)
    band = [v for row in s["band"]["coverage_of_two_se_band"].values() for v in row.values()]
    check("two-standard-error band, lowest coverage (%)", 100 * min(band), 89.5, 0.05)
    check("two-standard-error band, highest coverage (%)", 100 * max(band), 95.5, 0.05)
    r = json.loads((RES / "leverage_size.json").read_text(encoding="utf-8"))["rejection_rate_at_5_percent"]
    check("leverage effect: Gaussian test rejects (%)", 100 * r["gaussian"], 18, 0.5)
    check("leverage effect: sign test rejects (%)", 100 * r["wild"], 6, 0.5)


def horizon_test():
    print("\nHorizon test (results/horizon_test.csv, full_sample.csv)")
    t = pd.read_csv(RES / "horizon_test.csv")
    full = t[t["sample"] == "full"].set_index(["market", "h"])
    for m, gap, p, g in zip(MARKETS, (0.43, 0.29, 0.20, 0.50, 0.31, 0.03), (0.053, 0.123, 0.213, 0.088, 0.282, 0.299),
                            (0.001, 0.011, 0.056, 0.006, 0.087, 0.187)):
        check(f"{m}: 20-day gap", full.gap[m, 20], gap, 0.006)
        check(f"{m}: family-wise p, clustering kept", full.family_wild[m, 20], p, 0.001)
        check(f"{m}: family-wise p, Gaussian null", full.family_gaussian[m, 20], g, 0.001)
    check("US: p of the 20-day gap alone", full.p_wild["US", 20], 0.025, 0.001)
    check("Canada: p of the 20-day gap alone", full.p_wild["Canada", 20], 0.049, 0.001)
    half = t[(t.market == "US") & (t.h == 20)].set_index("sample")
    check("US: 20-day gap, first half", half.gap["first half"], 0.54, 0.005)
    check("US: 20-day gap, second half", half.gap["second half"], 0.32, 0.005)
    check("US: p of the 20-day gap alone, second half", half.p_wild["second half"], 0.25, 0.005)
    fs = table("full_sample.csv", ["market", "h"])
    kept = "Japan (bad prices kept)"
    check("US: one-day ratio", fs.beta["US", 1], -0.82, 0.005)
    check("Japan: one-day ratio", fs.beta["Japan", 1], -0.39, 0.005)
    check("Japan: one-day ratio with the two bad prices", fs.beta[kept, 1], 0.06, 0.005)
    check("Japan: standard error more than doubles with them", int(fs.se[kept, 1] > 2 * fs.se["Japan", 1]), 1, 0)


def first_order():
    print("\nProposition 4 on the data, post hoc (results/first_order_bound.csv)")
    b = table("first_order_bound.csv", "market")
    for m, rho, limit in zip(MARKETS, (0.11, 0.039, 0.026, 0.095, 0.16, 0.41), (0.56, 0.14, 0.09, 0.59, 0.83, 3.20)):
        check(f"{m}: predictability", b.rho[m], rho, 0.005)
        check(f"{m}: limit on the 20-day gap", b.bound_20[m], limit, 0.006)
    for m in ("UK", "Germany"):
        check(f"{m}: estimate no larger than noise", int(b.rho[m] <= b.noise_median[m]), 1, 0)
        check(f"{m}: 20-day gap over its limit", b.gap_20[m] / b.bound_20[m], 2.0, 0.3)
    others = ("US", "Canada", "Australia", "Japan")
    check("other markets with the 20-day gap inside the limit", int(sum(abs(b.gap_20[m]) <= b.bound_20[m] for m in others)), 4, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slow", action="store_true", help="also rerun the size, power and coverage simulation")
    args = ap.parse_args()
    prices = (ROOT / "data" / "prices" / "yahoo_SPY.csv").exists()
    bound_is_attained()
    run("analysis/frontier_map.py")
    run("analysis/leverage_size.py")
    if args.slow:
        run("analysis/simulation.py")
    if prices:
        for script in ("windows", "horizon_test", "first_order_bound"):
            run(f"analysis/{script}.py")
    else:
        print("\nNo prices in data/prices: the market analyses are skipped and their saved results are checked."
              "\nTo rerun them: pip install yfinance && python data/fetch_prices.py")
    run("plots.py")
    windows()
    simulated()
    horizon_test()
    first_order()
    print(f"\n{'all checks passed' if not failed else str(len(failed)) + ' checks FAILED'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
