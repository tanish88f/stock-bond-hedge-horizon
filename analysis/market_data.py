"""Load the daily prices. They are not redistributed: see data/README.md for how to fetch them."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "prices"
PAIRS = {"US": ("SPY", "IEF"), "UK": ("ISF_L", "IGLT_L"), "Germany": ("EXS1_DE", "EXX6_DE"),
         "Canada": ("XIU_TO", "XGB_TO"), "Australia": ("STW_AX", "IGB_AX"), "Japan": ("1306_T", "2510_T")}

# Yahoo quotes this fund at about a tenth of its price for two days (382.7, then 37.64 and 37.14, then 389.2).
BAD_PRICES = {"1306_T": ["2026-03-30", "2026-03-31"]}


def returns(market, clean=True):
    """Overlapping daily log returns, stock then bond. `clean=False` keeps the two bad Japanese prices."""
    legs = []
    for t in PAIRS[market]:
        p = pd.read_csv(DATA / f"yahoo_{t}.csv", index_col=0, parse_dates=True).iloc[:, 0]
        if clean:
            p = p.drop(pd.to_datetime(BAD_PRICES.get(t, [])))
        legs.append(p[p > 0].dropna())
    p = pd.concat(legs, axis=1, join="inner").sort_index()
    return np.log(p).diff().dropna()
