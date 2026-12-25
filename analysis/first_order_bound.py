"""How far could a first-order model move each market's hedge ratio? Post hoc.

For each market the predictability rho is the largest canonical correlation between yesterday's and today's pair of
returns. A first-order vector autoregression with that rho can move the h-day ratio from the one-day ratio by at most
(sigma_u / sigma_b) times a factor in rho and h. Sample values of rho are biased upward by noise, so each is set
against copies in which whole days have their sign flipped, which removes every serial correlation.

Writes results/first_order_bound.csv. Run: python analysis/first_order_bound.py  (needs the prices; a minute)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from hedge_horizon import gap_bound, horizon_beta, predictability  # noqa: E402
from market_data import PAIRS, returns  # noqa: E402

DRAWS, SEED, HORIZONS = 999, 20261224, (20, 60, 126)


def row(market, x, rng):
    x = x - x.mean(axis=0)
    g = x.T @ x / len(x)
    ratio = float(np.sqrt(g[0, 0] - g[0, 1] ** 2 / g[1, 1]) / np.sqrt(g[1, 1]))
    rho = predictability(x)
    noise = np.array([predictability(x * rng.choice([-1.0, 1.0], size=(len(x), 1))) for _ in range(DRAWS)])
    beta = horizon_beta(x, (1,) + HORIZONS)
    out = dict(market=market, days=len(x), sigma_ratio=ratio, rho=rho, noise_median=float(np.median(noise)),
               noise_q95=float(np.percentile(noise, 95)), beta_1=float(beta[0]))
    for k, h in enumerate(HORIZONS, 1):
        out[f"gap_{h}"] = float(beta[k] - beta[0])
        out[f"bound_{h}"] = float(gap_bound(rho, ratio, h))
    out["bound_long_run"] = float(gap_bound(rho, ratio))
    return out


def main():
    rng = np.random.default_rng(SEED)
    table = pd.DataFrame([row(m, returns(m).to_numpy(), rng) for m in PAIRS])
    table.to_csv(ROOT / "results" / "first_order_bound.csv", index=False, float_format="%.4f", lineterminator="\n")
    print(table.round(3).T.to_string())


if __name__ == "__main__":
    main()
