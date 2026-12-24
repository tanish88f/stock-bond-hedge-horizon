import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from hedge_horizon import HORIZONS, block_bootstrap, horizon_beta, reportable  # noqa: E402
from simulation import reject, simulate, truth  # noqa: E402

RES = ROOT / "results"


def direct(x, h):
    x = x - x.mean(axis=0)
    n = len(x)
    s = x.T @ x
    for l in range(1, h):
        g = x[l:].T @ x[:n - l]
        s = s + (1 - l / h) * (g + g.T)
    return s[0, 1] / s[1, 1]


def test_fft_matches_direct_sum():
    x = np.random.default_rng(0).standard_normal((400, 2)) @ [[1, 0.3], [0, 1]]
    assert horizon_beta(x) == pytest.approx([direct(x, h) for h in HORIZONS], rel=1e-10)


def test_one_day_is_the_regression_slope():
    x = np.random.default_rng(1).standard_normal((300, 2))
    assert horizon_beta(x, (1,))[0] == pytest.approx(np.polyfit(x[:, 1], x[:, 0], 1)[0])


def test_batches_equal_single_runs():
    x = np.random.default_rng(2).standard_normal((5, 300, 2))
    assert horizon_beta(x) == pytest.approx(np.array([horizon_beta(y) for y in x]))


def test_recovers_a_known_term_structure():
    x = simulate(300_000, np.random.default_rng(3), lead=0.5, clustered=False)
    assert horizon_beta(x) == pytest.approx(truth(0.5), abs=0.12)


def test_sign_flips_keep_daily_products():
    x = simulate(500, np.random.default_rng(4))
    y = x * np.random.default_rng(5).choice([-1.0, 1.0], size=(500, 1))
    assert (y[:, 0] * y[:, 1]) == pytest.approx(x[:, 0] * x[:, 1])


def test_a_large_effect_is_found():
    assert reject(simulate(2500, np.random.default_rng(6), lead=2.0), "wild", np.random.default_rng(7))


def test_reporting_rule():
    assert reportable(252, [0.2, 0.2, 0.2, 0.2]).tolist() == [True, True, False, False]
    assert reportable(2520, [0.2, 0.4, 0.2, 0.2]).tolist() == [True, False, True, True]


def test_bootstrap_is_reproducible():
    x = simulate(252, np.random.default_rng(8))
    assert np.array_equal(block_bootstrap(x, 20, seed=1), block_bootstrap(x, 20, seed=1))


def test_horizon_longer_than_window():
    with pytest.raises(ValueError):
        horizon_beta(np.zeros((50, 2)))


def test_saved_results_support_the_headline():
    t = pd.read_csv(RES / "horizon_test.csv")
    full = t[(t["sample"] == "full") & (t.h == 20) & ~t.market.str.contains("bad prices")].set_index("market")
    assert len(full) == 6 and (full.gap > 0).all()
    assert (full.family_wild > 0.05).all()
    assert set(full.index[full.family_gaussian < 0.05]) == {"US", "UK", "Canada"}
    c = pd.read_csv(RES / "coverage_by_horizon.csv")
    assert (c[(c.window == 252) & (c.h >= 60)].share == 0).all()


def test_saved_leverage_size():
    r = json.loads((RES / "leverage_size.json").read_text(encoding="utf-8"))["rejection_rate_at_5_percent"]
    assert r["wild"] < 0.08 < r["gaussian"]


def test_saved_simulation():
    r = json.loads((RES / "simulation.json").read_text(encoding="utf-8"))["test"]["rejection_rate_at_5_percent"]
    assert r["no effect, clustering"]["wild"] < 0.08 < r["no effect, clustering"]["gaussian"]
