"""Two checks on simulated data, where the truth is known.

1. Size and power of the horizon test, with and without volatility clustering in the null draws.
2. Coverage of the plus-or-minus two standard error band used by the reporting rule.

Bond and stock returns share one GARCH(1,1) volatility with Student-t(6) shocks. In the power runs, the
stock return also loads on yesterday's bond return, which raises the 20-day hedge ratio by `lead` times
19/20. Writes results/simulation.json. Run: python analysis/simulation.py [size|cover]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hedge_horizon import HORIZONS, block_bootstrap, horizon_beta  # noqa: E402

RATIO, RHO = 2.3, -0.3   # stock volatility over bond volatility, correlation


def simulate(n, rng, lead=0.0, clustered=True, burn=500):
    m = n + burn
    z = rng.standard_normal((m, 2)) @ np.linalg.cholesky([[1, RHO], [RHO, 1]]).T
    if clustered:
        g = rng.chisquare(6, m) / 6
        z = z / np.sqrt(g)[:, None] * np.sqrt(4 / 6)
        v, h = np.empty(m), 1.0
        s = (z**2).mean(axis=1)
        for t in range(m):
            v[t] = h
            h = 0.02 + 0.10 * h * s[t] + 0.88 * h
        z = z * np.sqrt(v)[:, None]
    x = z * [RATIO, 1.0]
    x[1:, 0] += lead * x[:-1, 1]
    return x[burn:]


def truth(lead):
    base = RATIO * RHO
    return np.array([base + lead * (1 - 1 / h) for h in HORIZONS])


def reject(x, kind, rng, reps=199):
    x = x - x.mean(axis=0)
    n = len(x)
    if kind == "wild":
        y = x[None] * rng.choice([-1.0, 1.0], size=(reps, n, 1))
    else:
        y = rng.standard_normal((reps, n, 2)) @ np.linalg.cholesky(np.cov(x, rowvar=False)).T
    gap = lambda b: b[..., 1:] - b[..., :1]
    d, o = gap(horizon_beta(y)), gap(horizon_beta(x))
    sd = d.std(axis=0, ddof=1)
    return (1 + (np.abs(d / sd).max(axis=1) >= np.abs(o / sd).max()).sum()) / (reps + 1) <= 0.05


def size_and_power(sims=400, n=2500):
    out = {}
    for name, lead, clustered in (("no effect, no clustering", 0.0, False), ("no effect, clustering", 0.0, True),
                                  ("20-day gap 0.45, clustering", 0.45 / 0.95, True),
                                  ("20-day gap 0.90, clustering", 0.90 / 0.95, True)):
        hits = {"wild": 0, "gaussian": 0}
        for i in range(sims):
            rng = np.random.default_rng([11, i])
            x = simulate(n, rng, lead, clustered)
            for k in hits:
                hits[k] += int(reject(x, k, rng))
        out[name] = {k: v / sims for k, v in hits.items()}
        print(name, out[name], flush=True)
    return dict(days=n, simulations=sims, rejection_rate_at_5_percent=out)


def coverage(sims=400):
    out, lead = {}, 0.4
    for w in (252, 504, 1260, 2520):
        hit = np.zeros(len(HORIZONS))
        for i in range(sims):
            x = simulate(w, np.random.default_rng([13, i]), lead)
            se = block_bootstrap(x, 100, seed=i).std(axis=0, ddof=1)
            hit += np.abs(horizon_beta(x) - truth(lead)) <= 2 * se
        out[str(w)] = {str(h): round(v, 4) for h, v in zip(HORIZONS, hit / sims)}
        print(w, out[str(w)], flush=True)
    return dict(simulations=sims, coverage_of_two_se_band=out)


if __name__ == "__main__":
    path = ROOT / "results" / "simulation.json"
    which = sys.argv[1:] or ["size", "cover"]
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if "size" in which:
        res["test"] = size_and_power()
    if "cover" in which:
        res["band"] = coverage()
    path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")
