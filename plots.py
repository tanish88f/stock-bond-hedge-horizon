"""Draw the figures and the paper's tables from the saved results. Run: python plots.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES, FIG, TAB = ROOT / "results", ROOT / "figures", ROOT / "paper" / "tables"
INK, MUTED, GRID, BLUE, ORANGE, GREY = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#b9b9b9"
MARKETS = ["US", "UK", "Germany", "Canada", "Australia", "Japan"]
HOR = [1, 20, 60, 126]
YEARS = {252: "1 year", 504: "2 years", 1260: "5 years", 2520: "10 years"}


def style(ax, grid="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, colors=MUTED, labelsize=9.5)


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


def summary(cov, test):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.1), gridspec_kw={"width_ratios": [1, 1.1]})
    x = np.arange(4)
    ends = {}
    for w, c in ((252, "#a9cdf6"), (1260, "#6ba7ee"), (2520, "#257de0")):
        y = [cov[(cov.window == w) & (cov.h == h)].share.mean() * 100 for h in HOR]
        a.plot(x, y, "-o", color=c, lw=2, ms=7, mec="white", mew=1.2)
        ends[w] = y
    for w, (px, py) in {252: (0.12, 38), 1260: (1.17, 64), 2520: (1.68, 78)}.items():
        a.text(px, py, YEARS[w], fontsize=9.5)
    a.set_xticks(x, ["1 day", "20 days", "60 days", "126 days"])
    a.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    a.set_ylim(-3, 106)
    a.set_xlabel("holding period of the hedge", fontsize=9.5, color=MUTED)
    a.set_title("Windows that support a hedge ratio, by window length", loc="left", fontsize=11, pad=10)
    style(a)

    t = test[(test["sample"] == "full") & (test.h == 20)].set_index("market")
    y = np.arange(len(MARKETS))[::-1]
    for yi, m in zip(y, MARKETS):
        r = t.loc[m]
        b.plot([-1.96 * r.sd_wild, 1.96 * r.sd_wild], [yi, yi], color=GREY, lw=9, solid_capstyle="butt")
        b.plot(r.gap, yi, "o", color=ORANGE, ms=9, mec="white", mew=1.4)
        b.text(1.0, yi, f"p = {r.family_wild:.2f}", va="center", fontsize=9.5)
    b.axvline(0, color=MUTED, lw=1)
    b.set_yticks(y, MARKETS)
    b.tick_params(axis="y")
    b.set_xlim(-0.95, 1.3)
    b.set_xticks([-0.8, -0.4, 0, 0.4, 0.8])
    b.set_xlabel("20-day minus 1-day hedge ratio. Grey: 95% range if there is no effect", fontsize=9.5, color=MUTED)
    b.set_title("The horizon effect against its noise", loc="left", fontsize=11, pad=10)
    style(b, "x")
    b.tick_params(axis="y", colors=INK)
    fig.tight_layout(w_pad=2.5)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "summary.png", dpi=170, facecolor="white")
    fig.savefig(ROOT / "paper" / "summary.pdf", metadata={"CreationDate": None})


def rolling(w):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True)
    for ax, h, c in zip(axes, (1, 20), (BLUE, ORANGE)):
        d = w[(w.market == "US") & (w.window == 252) & (w.h == h)].sort_values("end")
        t = pd.to_datetime(d.end)
        ax.fill_between(t, d.beta - 2 * d.se, d.beta + 2 * d.se, color=c, alpha=0.18, lw=0)
        ax.plot(t, d.beta, color=c, lw=1.6)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(f"{h}-day hedge ratio" if h > 1 else "1-day hedge ratio", loc="left", fontsize=9.5)
        ax.set_ylim(-4.5, 3)
        style(ax)
        ax.tick_params(labelsize=8.5)
    fig.tight_layout()
    fig.savefig(ROOT / "paper" / "rolling.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG / "rolling.png", dpi=150)


def write(name, lines):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def tables(cov, test, d, sim):
    rows = [r"\begin{tabular}{llcccccc}\toprule", "Window & Horizon & " + " & ".join(MARKETS) + r"\\\midrule"]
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

    rows = [r"\begin{tabular}{lccc}\toprule", r"Market & Lowest & Highest & Typical range within 5 years\\\midrule"]
    rows += [f"{r.market} & ${r.lowest:.2f}$ & ${r.highest:.2f}$ & {r.median_range_in_5_years:.2f}" + r"\\"
             for r in d.itertuples()]
    write("drift.tex", rows + [r"\bottomrule\end{tabular}"])


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42})
    w = pd.read_csv(RES / "windows.csv")
    cov, test = pd.read_csv(RES / "coverage_by_horizon.csv"), pd.read_csv(RES / "horizon_test.csv")
    d = drift(w)
    summary(cov, test)
    rolling(w)
    sim = json.loads((RES / "simulation.json").read_text(encoding="utf-8"))
    if "test" in sim:
        tables(cov, test, d, sim)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
