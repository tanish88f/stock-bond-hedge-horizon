# Prices

Yahoo's terms do not allow redistribution, so the prices are not here. Fetch them with

```bash
pip install yfinance
python data/fetch_prices.py
```

Adjusted prices change when dividends are paid, so later downloads can differ slightly from the ones used in
the paper. Check for obvious errors. `analysis/market_data.py` drops two days on which Yahoo quoted the
Japanese equity fund at a tenth of its price.
