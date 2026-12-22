"""Draw the figures and the paper's tables from the saved results. Run: python plots.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from figstyle import BLUE, BLUES, FULL, INK, LIGHT, ORANGE, clean, dot, panel, plt, save
from figstyle import rows as names

ROOT = Path(__file__).resolve().parent
RES, FIG, TAB = ROOT / "results", ROOT / "paper" / "figs", ROOT / "paper" / "tables"
MARKETS = ["US", "UK", "Germany", "Canada", "Australia", "Japan"]
HOR = [1, 20, 60, 126]
YEARS = {252: "1 year", 504: "2 years", 1260: "5 years", 2520: "10 years"}


def drift(w):
    """How far the one-year, one-day hedge ratio moves inside each five-year span."""
    one = w[(w.window == 252) & (w.h == 1)].sort_values("end")
    rows = []
    for m in MARKETS:
        b = one[one.market == m].beta.to_numpy()
        k = 17  # quarterly estimates whose windows all fall inside five years
        spans = [np.ptp(b[i:i + k]) for i in range(len(b) - k + 1)]
        rows.append(dict(market=m, lowest=b.min(), highest=b.max(), median_range_in_5_years=np.median(spans)))
    d = pd.DataFrame(rows)
    d.to_csv(RES / "drift.csv", index=False, float_format="%.3f", lineterminator="\n")
    return d


def ratio(ax, w, market, h, color):
    """One-year hedge ratios with a band of two standard errors each way."""
    d = w[(w.market == market) & (w.window == 252) & (w.h == h)].sort_values("end")
    t = pd.to_datetime(d.end)
    ax.fill_between(t, d.beta - 2 * d.se, d.beta + 2 * d.se, color=color, alpha=.2, lw=0)
    ax.plot(t, d.beta, color=color, lw=1.2)
    ax.axhline(0, color=INK, lw=.8)
    ax.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator(10))
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
    clean(ax)


def summary(w, cov, test):
    fig = plt.figure(figsize=(FULL, 2.3))
    a, b, c = fig.add_axes([.052, .2, .25, .65]), fig.add_axes([.372, .2, .25, .65]), fig.add_axes([.735, .2, .255, .65])
    x = np.arange(4)
    for days, color, (px, py) in ((252, BLUES[0], (.3, 26)), (1260, BLUES[1], (1.12, 66)), (2520, BLUES[3], (1.5, 86))):
        a.plot(x, [cov[(cov.window == days) & (cov.h == h)].share.mean() * 100 for h in HOR], "-o", color=color, ms=4.6, mec="white", mew=.7)
        a.text(px, py, YEARS[days].split()[0] + " yr", fontsize=7, ha="left")
    a.set_xticks(x, HOR)
    a.set_yticks([0, 50, 100])
    a.set_ylim(-3, 106)
    a.set_xlabel("holding period of the hedge (days)")
    a.set_ylabel("windows that suffice (%)", labelpad=1)
    clean(a)
    panel(a, "a", "How much data it takes")

    ratio(b, w, "US", 1, BLUE)
    b.set_ylim(-3.4, 1.8)
    b.set_ylabel("one-day hedge ratio", labelpad=1)
    b.set_xlabel("end of the one-year window")
    panel(b, "b", "The ratio itself moves (U.S.)")

    t = test[(test["sample"] == "full") & (test.h == 20)].set_index("market").loc[MARKETS]
    y = np.arange(len(MARKETS))[::-1]
    c.hlines(y, -1.96 * t.sd_wild, 1.96 * t.sd_wild, color=LIGHT, lw=7)
    c.axvline(0, color=INK, lw=.8)
    dot(c, t.gap, y, ORANGE)
    for yi, p in zip(y, t.family_wild):
        c.text(1.36, yi, f"{p:.3f}" if p < .1 else f"{p:.2f}", va="center", ha="right", fontsize=7)
    c.text(1.36, 5.62, "p", ha="right", fontsize=7, style="italic")
    names(c, MARKETS, y)
    c.set_xlim(-.95, 1.36)
    c.set_ylim(-.6, 5.9)
    c.set_xticks([-.8, 0, .8])
    c.set_xlabel("20-day minus 1-day hedge ratio")
    clean(c, "x")
    panel(c, "c", "Horizon effect against its noise", x=-.36)
    save(fig, "summary", FIG, ROOT / "figures/summary.png")


def rolling(w):
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 2.75), sharex=True, sharey=True)
    fig.subplots_adjust(.052, .09, .99, .93, wspace=.09, hspace=.33)
    for ax, m in zip(axes.flat, MARKETS):
        ratio(ax, w, m, 1, BLUE)
        ax.set_title(m, loc="left", pad=3, fontsize=7.5, color=INK)
        ax.set_ylim(-3.6, 2.6)
    for ax in axes[:, 0]:
        ax.set_ylabel("hedge ratio", labelpad=1)
    save(fig, "rolling", FIG, ROOT / "figures/rolling.png")


def write(name, lines):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def tables(cov, test, d, sim):
    rows = [r"\begin{tabular}{@{}lrrrrrrr@{}}\toprule", "Window & $h$ & US & UK & Ger. & Can. & Aus. & Jap." + r"\\\midrule"]
    for w, name in YEARS.items():
        for k, h in enumerate(HOR[:3] if w < 1260 else HOR):
            v = cov[(cov.window == w) & (cov.h == h)].set_index("market").share
            cells = [f"{100 * v[m]:.0f}" if m in v else "--" for m in MARKETS]
            rows.append((name if k == 0 else "") + f" & {h} & " + " & ".join(cells) + r"\\")
        if w != 2520:
            rows.append(r"\addlinespace")
    write("windows.tex", rows + [r"\bottomrule\end{tabular}"])

    rows = [r"\begin{tabular}{lrrrrcc}\toprule",
            r" & \multicolumn{3}{c}{Gap to the 1-day ratio} & Null s.d. & \multicolumn{2}{c}{Family-wise $p$}\\"
            r"\cmidrule(lr){2-4}\cmidrule(lr){6-7}",
            r"Market & 20 days & 60 days & 126 days & at 20 days & Clustering kept & Gaussian null\\\midrule"]
    f = test[test["sample"] == "full"]
    for m in MARKETS:
        r = f[f.market == m].set_index("h")
        rows.append(f"{m} & " + " & ".join(f"${r.gap[h]:+.2f}$" for h in (20, 60, 126)) + f" & {r.sd_wild[20]:.2f} & "
                    f"{r.family_wild[20]:.3f} & {r.family_gaussian[20]:.3f}" + r"\\")
    write("test.tex", rows + [r"\bottomrule\end{tabular}"])

    rows = [r"\begin{tabular}{lcc}\toprule", r"Simulated data & Clustering kept & Gaussian null\\\midrule"]
    for k, v in sim["test"]["rejection_rate_at_5_percent"].items():
        rows.append(f"{k[0].upper() + k[1:]} & {100 * v['wild']:.1f}" + r"\% & " + f"{100 * v['gaussian']:.1f}" + r"\%\\")
    write("size.tex", rows + [r"\bottomrule\end{tabular}"])

    rows = [r"\begin{tabular}{lccc}\toprule", r"Market & Lowest & Highest & Range in 5 years\\\midrule"]
    rows += [f"{r.market} & ${r.lowest:.2f}$ & ${r.highest:.2f}$ & {r.median_range_in_5_years:.2f}" + r"\\"
             for r in d.itertuples()]
    write("drift.tex", rows + [r"\bottomrule\end{tabular}"])


def main():
    w = pd.read_csv(RES / "windows.csv")
    cov, test = pd.read_csv(RES / "coverage_by_horizon.csv"), pd.read_csv(RES / "horizon_test.csv")
    d = drift(w)
    summary(w, cov, test)
    rolling(w)
    sim = json.loads((RES / "simulation.json").read_text(encoding="utf-8"))
    if "test" in sim:
        tables(cov, test, d, sim)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
