"""Download adjusted daily closes from Yahoo Finance into data/prices. Run: python data/fetch_prices.py [TICKER ...]"""
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

OUT = Path(__file__).resolve().parent / "prices"
TICKERS = ["SPY", "IEF", "ISF.L", "IGLT.L", "EXS1.DE", "EXX6.DE", "XIU.TO", "XGB.TO", "STW.AX", "IGB.AX", "1306.T", "2510.T"]
END = "2026-07-04"   # the day after the last date used in the paper

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for t in sys.argv[1:] or TICKERS:
        p = yf.Ticker(t).history(start="1990-01-01", end=END, auto_adjust=True)
        if len(p) == 0:
            sys.exit(f"Yahoo returned no prices for {t}. Nothing was written for it. Try again later.")
        p = p["Close"]
        p.index = pd.to_datetime(p.index).tz_localize(None)
        p = p[p > 0].dropna().rename(t)
        p.to_frame().to_csv(OUT / f"yahoo_{t.replace('.', '_')}.csv")
        print(t, len(p), p.index[0].date(), p.index[-1].date())
