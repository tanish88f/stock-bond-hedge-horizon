# How far ahead can one year of data see? The stock–bond hedge ratio by horizon

Hedge ratios are estimated from daily returns and used for holding periods of weeks or months. This project
asks how much data it takes to say anything about a longer horizon, and whether the ratio really changes with
the horizon. In six markets, one year of data usually does not support a horizon beyond a day, and the apparent
change is within the noise once volatility clustering and the testing of three horizons are allowed for. A model in which each day depends only on the
day before can move the ratio only as far as yesterday's returns predict today's; a post-hoc check finds that in two of the six
markets the observed 20-day change is larger than the estimated predictability and daily covariance allow, by an amount noise can explain.

![Three panels. a: a one-year window cut into blocks of 1, 20, 60 and 126 days; only the first two give ten or more blocks. b: a map of the standard error of the hedge ratio over window length and horizon, with the data marked. c: the longer the span, the further the one-day ratio moves, well beyond what noise alone gives.](figures/frontier.png)

**a:** one year holds 12 blocks of 20 days and only 4 of 60. **b:** colour is twice the standard error in simulated data,
circles are the data, combined over markets, and the number in each circle is the percentage of windows that pass. A window passes when it
holds at least ten blocks and pins the ratio down to within 0.75. **c:** a longer window has less noise, but the ratio moves
inside it.

The paper is [paper/main.pdf](paper/main.pdf), version 3.0, December 2026. It has not been peer reviewed.

## The idea

The hedge ratio for an `h`-day holding period is the slope of `h`-day stock returns on `h`-day bond returns.
If daily returns are serially uncorrelated, it is the same at every horizon. To test that, flip the sign of
both returns on randomly chosen days. The flips keep the size of every return, the stock–bond product of every
day and the whole pattern of volatility, and they remove all serial correlation.

## What is proved

| | Result |
|---|---|
| Proposition 1 | For a fixed horizon the estimate improves with more data. If the horizon grows with the window, it never settles. |
| Proposition 2 | The chance that the reporting rule is met and a ratio wrong by 1.5 or more still looks right is at most the miss rate of the error band. |
| Proposition 3 | If reversing the signs of any days leaves the law of the returns unchanged, the sign test rejects no more often than its level. |
| Proposition 4 | In a first-order vector autoregression the hedge ratio at any horizon differs from the one-day ratio by at most a known function of the daily covariance and the predictability; the long-run limit is (σ_u/σ_b)·2ρ/(1−ρ²) and is attained. |

## What the data show

| Market | 20-day minus 1-day ratio | p (all horizons), clustering kept | p (all horizons), clustering ignored |
|---|---|---|---|
| United States | +0.43 | 0.053 | 0.001 |
| United Kingdom | +0.29 | 0.12 | 0.011 |
| Germany | +0.20 | 0.21 | 0.056 |
| Canada | +0.50 | 0.09 | 0.006 |
| Australia | +0.31 | 0.28 | 0.087 |
| Japan | +0.03 | 0.30 | 0.19 |

- The p-values allow for testing 20, 60 and 126 days together, and no market is then significant with clustering kept.
  With clustering kept, the 20-day gap alone is significant at 5% in the United States and Canada.
- In simulations with clustered volatility and no effect, the usual Gaussian test rejects 14% of the time at a
  nominal 5%. The sign-flip test rejects 5%. When volatility also reacts more to falls than to rises, the figures
  are 18% and 6% ([analysis/leverage_size.py](analysis/leverage_size.py)).
- Post hoc: in the United Kingdom and Germany the 20-day gaps (0.29 and 0.20) are about twice what a first-order
  model with the measured daily covariance and predictability allows (0.14 and 0.09), an excess within sampling noise. In the other four
  markets the gaps are inside the limit.
- Longer windows do not solve the problem. One-year estimates of the one-day ratio typically range over 1 to 2
  within five years; estimation noise alone gives about 0.6 in simulation.

## Limits

- **This corrects my earlier result.** An earlier version reported a horizon effect in three markets. It had
  changed its pass rule after seeing the data, and its test ignored days when stocks and bonds are volatile
  together. The original plan and results are in [registration/](registration/README.md).
- The sign-flip test was chosen after that, on the same data. It is a correction, not a pre-registered test.
- The test is not strong. With ten years of data it finds a true gap of 0.45 less than half the time.
- Prices come from one vendor, and two bad Japanese prices had to be removed.
- Nothing here tests whether a horizon-matched hedge performs better.

## Reproduce

```bash
pip install -r requirements.txt
python reproduce.py
```

This reruns the computations that need no market data, rebuilds the figures and tables, and checks the paper's headline
numbers against the results, printing PASS or FAIL for each. `python reproduce.py --slow` also reruns the size, power
and coverage simulation (about four minutes). `python -m pytest` runs the tests.

The market results need daily prices, which I cannot redistribute. With them in `data/prices`, `python reproduce.py`
reruns the market analyses too:

```bash
pip install yfinance
python data/fetch_prices.py
python reproduce.py
```

To use the method on your own returns:

```python
from hedge_horizon import horizon_beta, block_bootstrap, reportable

beta = horizon_beta(x)                          # x has two columns, stock then bond; 1, 20, 60, 126 days
se = block_bootstrap(x).std(axis=0, ddof=1)
ok = reportable(len(x), se)
```

## Where the numbers come from

| Result | Script | Saved output |
|---|---|---|
| Windows that support each horizon | `analysis/windows.py` | `results/coverage_by_horizon.csv`, `results/windows.csv` |
| Horizon test | `analysis/horizon_test.py` | `results/horizon_test.csv` |
| Size, power and coverage | `analysis/simulation.py` | `results/simulation.json` |
| Movement of the one-day ratio | `plots.py` | `results/drift.csv` |
| Size with a leverage effect | `analysis/leverage_size.py` | `results/leverage_size.json` |
| Simulated error map and noise-only range | `analysis/frontier_map.py` | `results/frontier_map.csv`, `results/noise_range.csv` |
| Full-sample ratios, with and without two bad prices | `analysis/windows.py` | `results/full_sample.csv` |
| First-order limit (post hoc) | `analysis/first_order_bound.py` | `results/first_order_bound.csv` |

## What's here

```
hedge_horizon.py  estimator, standard error, reporting rule, predictability and the first-order limit
reproduce.py      reruns the computations and checks the paper's numbers
plots.py          figures and tables
figstyle.py       common figure style
analysis/         one script per analysis
data/             how to fetch the prices
results/          saved output
paper/            the paper and its LaTeX source
lean/             Lean proofs of Propositions 2 and 3 and of the long-run limit
registration/     the plan and results of the earlier study, as written
tests/            checks of the code and of the saved results
```

Proposition 4 applies Theorems 1 and 2 of the companion working paper
[Zero-frequency geometry](https://github.com/tanish88f/zero-frequency-geometry) by the same author.

This is research on measuring risk. It is not a trading strategy or investment advice.

To cite the paper: Singh, T. (2026). *How Far Ahead Can One Year of Data See? The Horizon of the Stock-Bond Hedge Ratio in Six Markets*. Preprint, version 3.0.
https://github.com/tanish88f/stock-bond-hedge-horizon

DOIs are reserved for the paper (10.6084/m9.figshare.35468980) and the code (10.6084/m9.figshare.35468983). They are not active yet,
so please cite this repository for now. See also
[CITATION.cff](CITATION.cff).

---

© 2026 Tanish Singh · Iowa State University · Code released under the [MIT License](LICENSE). The paper, results and
figures are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
