"""Draw the figures and the paper's tables from the saved results. Run: python plots.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from figstyle import (BLUES, DASH, FAINT, FULL, GREY, INK, LIGHT, MUTED, ORANGE, RUSTS, SEQ_RUST, clean, dot, label,
                      plt, save)
from hedge_horizon import MAX_GAP, MIN_BLOCKS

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


def frontier(w, cov, grid, noise, d):
    """What one window can see: its blocks, the noise of the h-day ratio, and how far the ratio moves meanwhile."""
    W, H = FULL, 4.55
    fig = plt.figure(figsize=(W, H))
    box = lambda l, b, wd, h: fig.add_axes([l / W, b / H, wd / W, h / H])
    head = lambda x, y, t: fig.text(x / W, y / H, t, ha="left", va="bottom", fontsize=8)

    # (a) one year of daily returns cut into non-overlapping h-day blocks, to scale
    a = box(.42, 3.42, 5.82, .9)
    for row, h in enumerate(HOR[::-1]):
        n = 252 // h
        enough = n >= MIN_BLOCKS
        face = BLUES[2] if enough else RUSTS[2]
        for k in range(n):
            gap = .22 if h > 1 else .28
            a.add_patch(Rectangle((k * h + gap, row + .14), h - 2 * gap, .72, color=face, lw=0))
        if 252 % h:
            a.add_patch(Rectangle((n * h, row + .14), 252 % h, .72, facecolor="none", edgecolor=FAINT, lw=.5, hatch="////"))
        a.text(256, row + .5, f"{n} block" + ("s" if n > 1 else ""), va="center", fontsize=7.2,
               color=BLUES[4] if enough else RUSTS[3])
    a.set_xlim(0, 252)
    a.set_ylim(0, 4)
    a.set_yticks(np.arange(4) + .5, [f"$h={h}$" for h in HOR[::-1]])
    a.tick_params(axis="y", length=0)
    a.set_xticks([0, 63, 126, 189, 252])
    a.set_xlabel("trading day in a one-year window", labelpad=1)
    for side in ("top", "right", "left"):
        a.spines[side].set_visible(False)
    head(0.02, 4.37, f"(a)  One year holds few long blocks; the reporting rule asks for at least {MIN_BLOCKS}")

    # (b) the map: twice the standard error of the h-day ratio over window length and horizon
    b = box(.42, .36, 3.35, 2.42)
    g = grid.pivot(index="h", columns="window", values="sd") * 2
    levels = [.15, .25, .35, .5, .75, 1.0, 1.5, 2.0, 2.8]
    cmap = SEQ_RUST
    norm = BoundaryNorm(levels, cmap.N)
    mesh = b.contourf(g.columns, g.index, g.values, levels=levels, cmap=cmap, norm=norm)
    b.contour(g.columns, g.index, g.values, levels=[MAX_GAP], colors=INK, linewidths=1.5)
    T = np.array([252, 1260])
    b.plot(T, T / MIN_BLOCKS, color=INK, lw=1.0, ls=DASH)
    for (win, h), c in cov.groupby(["window", "h"]):
        share, two = 100 * c.share.mean(), 2 * c.median_se.median()
        b.plot(win, h, "o", ms=12.5, mfc=cmap(norm(min(two, 2.79))), mec=INK, mew=.7, clip_on=False, zorder=4)
        b.text(win, h, f"{share:.0f}", ha="center", va="center", fontsize=6.2, zorder=5, clip_on=False,
               color="white" if two > .75 else INK)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlim(225, 2850)
    b.set_ylim(.82, 160)
    b.set_xticks([252, 504, 1260, 2520], ["1", "2", "5", "10"])
    b.set_yticks(HOR, HOR)
    b.minorticks_off()
    b.set_xlabel("window length (years)", labelpad=1)
    b.set_ylabel("horizon $h$ (days)", labelpad=1)
    label(b, 1650, 9, "$2\\,$s.e.$\\,= 0.75$", ha="center", fontsize=7)
    label(b, 1000, 135, "$h = W/10$", ha="right", va="center", fontsize=7)
    cax = box(3.85, .36, .09, 2.42)
    bar = fig.colorbar(mesh, cax=cax, ticks=levels[1:-1])
    bar.ax.set_yticklabels([f"{v:g}" for v in levels[1:-1]])
    bar.outline.set_linewidth(.4)
    bar.ax.tick_params(labelsize=6.6, length=2)
    head(.02, 2.95, "(b)  Twice the standard error of $\\hat\\beta_h$")

    # (c) the other side: what a longer window averages over
    c = box(4.72, .36, 2.24, 2.42)
    c.fill_between(noise.years, noise.low, noise.high, color=LIGHT, lw=0)
    c.plot(noise.years, noise["median"], color=GREY, lw=1.1)
    one = w[(w.window == 252) & (w.h == 1)].sort_values("end")
    spans = (2, 3, 5, 7, 10)
    moved = []
    for m in MARKETS:
        v = one[one.market == m].beta.to_numpy()
        pts = [(y, np.median([np.ptp(v[i:i + 4 * y - 3]) for i in range(len(v) - 4 * y + 4)]))
               for y in spans if len(v) >= 4 * y - 3]
        c.plot(*zip(*pts), color=BLUES[1], lw=.6, alpha=.8)
        dot(c, *zip(*pts), BLUES[2], size=3.4)
        moved += pts
    mid = pd.DataFrame(moved, columns=["y", "v"]).groupby("y").v.median()
    c.plot(mid.index, mid.values, color=BLUES[4], lw=2)
    for h, color in ((20, RUSTS[1]), (60, RUSTS[3])):
        t = cov[cov.h == h].groupby("window").median_se.median() * 2
        t = t[t.index > 252]
        c.plot(t.index / 252, t.values, color=color, lw=1.1, ls=DASH)
        dot(c, t.index / 252, t.values, color, marker="s", size=4)
    c.set_xlim(1.7, 10.3)
    c.set_ylim(0, 2.45)
    c.set_xticks([2, 3, 5, 7, 10])
    c.set_yticks([0, .5, 1, 1.5, 2])
    c.set_xlabel("length of the span or window (years)", labelpad=1)
    c.set_ylabel("in units of the hedge ratio", labelpad=1)
    label(c, 2.0, 2.33, "movement of the one-day ratio", BLUES[4], fontsize=6.8, va="center")
    label(c, 6.0, .20, "range from noise alone", MUTED, fontsize=6.8, va="center", ha="center")
    label(c, 10.3, 1.00, "$2\\,$s.e., 60 days", RUSTS[3], fontsize=6.8, ha="right")
    label(c, 10.3, .40, "$2\\,$s.e., 20 days", RUSTS[2], fontsize=6.8, ha="right")
    clean(c)
    head(4.3, 2.95, "(c)  A longer window averages over change")
    save(fig, "frontier", FIG, ROOT / "figures/frontier.png")


def summary(cov, test):
    W, H = FULL, 2.75
    fig = plt.figure(figsize=(W, H))
    box = lambda l, b, wd, h: fig.add_axes([l / W, b / H, wd / W, h / H])
    a = box(.44, .38, 1.85, 2.0)
    x = np.arange(4)
    for (days, name), color in zip(YEARS.items(), (BLUES[0], BLUES[1], BLUES[2], BLUES[4])):
        c = cov[cov.window == days]
        share = [c[c.h == h].share.mean() * 100 for h in HOR]
        a.plot(x, share, "-o", color=color, ms=3.8, mec="white", mew=.5, clip_on=False, zorder=3)
    for text, px, py, color in (("1 year", .58, 25, BLUES[1]), ("2", 1.12, 41, BLUES[2]), ("5", 1.45, 52, BLUES[2]),
                                ("10 years", 1.75, 87, BLUES[4])):
        label(a, px, py, text, color, fontsize=6.8)
    a.set_xticks(x, HOR)
    a.set_xlim(-.15, 3.15)
    a.set_yticks([0, 50, 100])
    a.set_ylim(0, 103)
    a.set_xlabel("horizon $h$ (days)")
    a.set_ylabel("windows that pass (%)", labelpad=0)
    clean(a, "y")
    fig.text(.02 / W, 2.55 / H, "(a)  Windows that pass the rule", fontsize=8)

    f = test[~test.market.str.contains("bad prices")].set_index(["market", "sample", "h"]).sort_index()
    hs = HOR[1:]
    for k, m in enumerate(MARKETS):
        row, col = divmod(k, 3)
        ax = box(2.82 + col * 1.41, 1.45 - row * 1.07, 1.3, .86)
        full = f.loc[(m, "full")].loc[hs]
        xs = np.arange(3)
        ax.bar(xs, 2 * 1.96 * full.sd_wild, bottom=-1.96 * full.sd_wild, width=.62, color=LIGHT)
        ax.axhline(0, color=INK, lw=.7)
        for sample, off, marker in (("first half", -.17, "<"), ("second half", .17, ">")):
            dot(ax, xs + off, f.loc[(m, sample)].loc[hs].gap, BLUES[2], size=3.6, hollow=True, marker=marker)
        dot(ax, xs, full.gap, ORANGE, size=5.2)
        p = full.family_wild.iloc[0]
        ax.set_title(m, loc="left", pad=1, fontsize=7.5)
        ax.set_title(f"$p={p:.3f}$" if p < .1 else f"$p={p:.2f}$", loc="right", pad=1, fontsize=7.2)
        ax.set_ylim(-2.0, 2.0)
        ax.set_xlim(-.5, 2.5)
        ax.set_yticks([-1, 0, 1], ["−1", "0", "1"] if col == 0 else [])
        ax.set_xticks(xs, hs if row else [])
        ax.tick_params(axis="x", length=0 if not row else 2.4)
        clean(ax)
        if col == 0:
            ax.set_ylabel("gap to 1 day", labelpad=2)
        if row and col == 1:
            ax.set_xlabel("horizon $h$ (days)", labelpad=1)
    fig.text(2.45 / W, 2.55 / H, "(b)  Gap $\\hat\\beta_h-\\hat\\beta_1$ against its noise", fontsize=8)
    handles = [Line2D([], [], marker="o", ls="none", mfc=ORANGE, mec="white", ms=5.2, label="full sample"),
               Line2D([], [], marker="<", ls="none", mfc="white", mec=BLUES[2], ms=3.8, label="first half"),
               Line2D([], [], marker=">", ls="none", mfc="white", mec=BLUES[2], ms=3.8, label="second half")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=3, handletextpad=.2,
               columnspacing=.8, fontsize=6.8, borderaxespad=.1)
    save(fig, "summary", FIG)


def rolling(w):
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.0), sharex=True, sharey=True)
    fig.subplots_adjust(.058, .075, .99, .86, wspace=.07, hspace=.22)
    for ax, m in zip(axes.flat, MARKETS):
        for years, color, lw in ((252, BLUES[2], .9), (1260, RUSTS[3], 1.6)):
            d = w[(w.market == m) & (w.window == years) & (w.h == 1)].sort_values("end")
            t = pd.to_datetime(d.end)
            ax.fill_between(t, d.beta - 2 * d.se, d.beta + 2 * d.se,
                            color=BLUES[0] if years == 252 else RUSTS[0], alpha=.55, lw=0)
            ax.plot(t, d.beta, color=color, lw=lw)
        ax.axhline(0, color=INK, lw=.7)
        ax.set_title(m, loc="left", pad=3, fontsize=8)
        ax.set_ylim(-3.6, 2.2)
        ax.set_yticks([-3, -2, -1, 0, 1, 2], ["−3", "−2", "−1", "0", "1", "2"])
        ax.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator(5))
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
        clean(ax, "y")
    for ax in axes[:, 0]:
        ax.set_ylabel("one-day hedge ratio", labelpad=0)
    handles = [Line2D([], [], color=BLUES[2], lw=1.2, label="one-year windows"),
               Line2D([], [], color=RUSTS[3], lw=1.8, label="five-year windows")]
    fig.legend(handles=handles, loc="upper center", ncol=2, borderaxespad=.1)
    save(fig, "rolling", FIG)


def write(name, lines):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def tables(cov, test, d, sim):
    bound = pd.read_csv(RES / "first_order_bound.csv").set_index("market")
    rows = [r"\begin{tabular}{@{}lccccccc@{}}\toprule",
            r" & & & \multicolumn{2}{c}{Random signs} & 20-day & \multicolumn{2}{c}{Limit}\\\cmidrule(lr){4-5}\cmidrule(l){7-8}",
            r"Market & $\sigma_u/\sigma_b$ & $\hat\rho$ & median & 95th & gap & 20 d. & long\\\midrule"]
    for m in MARKETS:
        r = bound.loc[m]
        rows.append(f"{m} & {r.sigma_ratio:.2f} & {r.rho:.3f} & {r.noise_median:.3f} & {r.noise_q95:.3f} & ${r.gap_20:+.2f}$ & "
                    f"{r.bound_20:.2f} & {r.bound_long_run:.2f}" + r"\\")
    write("bound.tex", rows + [r"\bottomrule\end{tabular}"])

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
    v = json.loads((RES / "leverage_size.json").read_text(encoding="utf-8"))["rejection_rate_at_5_percent"]
    rows.insert(4, "No effect, clustering with leverage & " + f"{100 * v['wild']:.1f}" + r"\% & "
                + f"{100 * v['gaussian']:.1f}" + r"\%\\")

    write("size.tex", rows + [r"\bottomrule\end{tabular}"])

    rows = [r"\begin{tabular}{lccc}\toprule", r"Market & Lowest & Highest & Range in 5 years\\\midrule"]
    rows += [f"{r.market} & ${r.lowest:.2f}$ & ${r.highest:.2f}$ & {r.median_range_in_5_years:.2f}" + r"\\"
             for r in d.itertuples()]
    write("drift.tex", rows + [r"\bottomrule\end{tabular}"])


def main():
    w = pd.read_csv(RES / "windows.csv")
    cov, test = pd.read_csv(RES / "coverage_by_horizon.csv"), pd.read_csv(RES / "horizon_test.csv")
    d = drift(w)
    frontier(w, cov, pd.read_csv(RES / "frontier_map.csv"), pd.read_csv(RES / "noise_range.csv"), d)
    summary(cov, test)
    rolling(w)
    sim = json.loads((RES / "simulation.json").read_text(encoding="utf-8"))
    if "test" in sim:
        tables(cov, test, d, sim)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
