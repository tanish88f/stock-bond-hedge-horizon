"""Size of the sign test when volatility reacts to the sign of the stock return (a leverage effect).

The sign test is justified when flipping the sign of a day leaves the law of the sample unchanged. That fails
if a fall in stocks raises tomorrow's volatility more than a rise does. This runs the two tests of
`analysis/simulation.py` on such data, with no horizon effect, so every rejection is a false alarm. The
volatility recursion is h' = 0.02 + (0.03 + 0.14 * [stock shock < 0]) h s + 0.88 h, with the same average
persistence as the symmetric one. Writes results/leverage_size.json. Run: python analysis/leverage_size.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from simulation import RATIO, RHO, reject  # noqa: E402

SIMS, DAYS, BURN, SEED = 400, 2500, 500, 11


def simulate(n, rng):
    """`simulation.simulate` without lead-lag, with the asymmetric volatility recursion."""
    m = n + BURN
    z = rng.standard_normal((m, 2)) @ np.linalg.cholesky([[1, RHO], [RHO, 1]]).T
    z = z / np.sqrt(rng.chisquare(6, m) / 6)[:, None] * np.sqrt(4 / 6)
    v, h = np.empty(m), 1.0
    s = (z**2).mean(axis=1)
    down = z[:, 0] < 0
    for t in range(m):
        v[t] = h
        h = 0.02 + (0.03 + 0.14 * down[t]) * h * s[t] + 0.88 * h
    return (z * np.sqrt(v)[:, None] * [RATIO, 1.0])[BURN:]


def main():
    hits = {"wild": 0, "gaussian": 0}
    for i in range(SIMS):
        rng = np.random.default_rng([SEED, i])
        x = simulate(DAYS, rng)
        for k in hits:
            hits[k] += int(reject(x, k, rng))
    out = dict(days=DAYS, simulations=SIMS, seed=SEED,
               rejection_rate_at_5_percent={k: v / SIMS for k, v in hits.items()})
    (ROOT / "results" / "leverage_size.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8",
                                                         newline="\n")
    print(out)


if __name__ == "__main__":
    main()
