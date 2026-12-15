"""
figures.py - figures of the report (called by analyze.py)

Rules followed: one y-axis per chart, log scales where values span decades,
fixed colour + marker + dash per algorithm (readable in black and white),
axes labelled with units, legends outside the data when they could hide it,
and every point of a "time vs n" curve is a size where ALL tested instances
of the plotted group were solved (no partial means mixed with timeouts).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

EXH = ["dfs_rec", "dfs_iter", "bfs"]
DP = ["dp_td", "dp_bu"]
EXACT = EXH + DP
GREEDY = ["greedy_value", "greedy_weight", "greedy_ratio"]
LABEL = {"dfs_rec": "Recursive DFS", "dfs_iter": "Iterative DFS", "bfs": "BFS",
         "dp_td": "DP top-down (memo)", "dp_bu": "DP bottom-up (table)",
         "greedy_value": "S1: highest value", "greedy_weight": "S2: lowest weight",
         "greedy_ratio": "S3: best value/weight"}
COLOR = {"dfs_rec": "#257de0", "dfs_iter": "#f47230", "bfs": "#00b894", "dp_td": "#f2a600", "dp_bu": "#ee7fac",
         "greedy_value": "#257de0", "greedy_weight": "#f47230", "greedy_ratio": "#00b894"}
MARK = {"dfs_rec": "o", "dfs_iter": "s", "bfs": "^", "dp_td": "D", "dp_bu": "v",
        "greedy_value": "o", "greedy_weight": "s", "greedy_ratio": "^"}
DASH = {"dfs_rec": "-", "dfs_iter": "--", "bfs": ":", "dp_td": "-.", "dp_bu": (0, (5, 1, 1, 1)),
        "greedy_value": "-", "greedy_weight": "--", "greedy_ratio": ":"}
SIZES = [10, 20, 30, 50, 75, 100, 150, 250, 400, 650, 1000, 1600, 2500, 4000, 10000]
FAM_SHORT = {"uncorrelated": "uncorr.", "weakly_correlated": "weakly corr.", "strongly_correlated": "strongly corr.",
             "inverse_strongly_correlated": "inverse str.", "almost_equal_weights": "almost eq. w",
             "subset_sum": "subset sum", "multiple_optima": "mult. optima", "greedy_trap": "greedy trap",
             "small_capacity": "small cap.", "large_capacity": "large cap."}
GRAY = "#666666"


def size_axis(ax, sizes=SIZES, label="number of items n (log scale)"):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(sizes))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}".replace(",", " ")))
    for t in ax.get_xticklabels():
        t.set_rotation(60)
    ax.set_xlabel(label)


def legend_top(ax, ncol=3, markerscale=1.0):
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=ncol, fontsize=8, handlelength=2.6,
              columnspacing=1.2, borderaxespad=0.3, markerscale=markerscale)


def fully_solved_means(df, algos, family=None, max_rep=10):
    """mean time / memory per (algorithm, n) over instances of one family, sampled replicates
    1..max_rep only (same instances for every algorithm), keeping only the sizes where every
    tested instance was solved."""
    d = df[df.algorithm.isin(algos) & (df.replicate <= max_rep) & (df.status != "NOT_RUN")]
    if family:
        d = d[d.family == family]
    rows = []
    for (a, n), g in d.groupby(["algorithm", "n"]):
        if len(g) and g.ok.all():
            rows.append(dict(algorithm=a, n=n, ms=g.time_ms_mean.median(), mem=g.peak_memory_bytes.median(),
                             count=len(g)))
    return pd.DataFrame(rows, columns=["algorithm", "n", "ms", "mem", "count"])


def first_failure(df, algo, family, max_rep=10):
    d = df[(df.algorithm == algo) & (df.family == family) & (df.replicate <= max_rep) & (df.status != "NOT_RUN")]
    bad = d[~d.ok]
    if bad.empty:
        return None
    n = bad.n.min()
    return n, bad[bad.n == n].status.mode().iloc[0]


def curves(ax, data, algos, y="ms", df=None, family=None):
    for a in algos:
        d = data[data.algorithm == a].sort_values("n")
        label = LABEL[a]
        if df is not None:
            f = first_failure(df, a, family)
            if f:
                label += f" ({'timeout' if f[1] == 'TIMEOUT' else 'memory limit'} at n={f[0]})"
        if not d.empty:
            ax.plot(d.n, d[y], color=COLOR[a], marker=MARK[a], linestyle=DASH[a], label=label)


def mark_failures(ax, df, algos, family, ytext):
    """write where each algorithm stops (first size with a timeout / memory limit)"""
    k = 0
    for a in algos:
        f = first_failure(df, a, family)
        if f:
            n, st = f
            ax.annotate(f"{LABEL[a]}: {'timeout' if st == 'TIMEOUT' else 'memory limit'} at n={n}",
                        xy=(0.98, ytext - 0.075 * k), xycoords="axes fraction", ha="right", va="top",
                        fontsize=7.5, color=GRAY)
            k += 1


# ---------------------------------------------------------------------------
def fig_exhaustive(df, save):
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.4))
    for ax, fam, title in [(axs[0, 0], "large_capacity", "(a) large_capacity family (about 90 % of the items fit)"),
                           (axs[0, 1], "greedy_trap", "(b) greedy_trap family (W ≤ 1 000)")]:
        m = fully_solved_means(df, EXH, fam)
        curves(ax, m, EXH, df=df, family=fam)
        ax.set_yscale("log")
        size_axis(ax, sorted(set(m.n)) if len(m) else SIZES)
        ax.set_ylabel("median time per instance (ms, log)")
        ax.set_title(title, pad=38)
        legend_top(ax, 2)
    ax = axs[1, 0]
    for a in EXH:
        d = df[(df.algorithm == a) & df.ok & (df.work > 0)]
        ax.scatter(d.work, d.time_ms_mean, s=5, color=COLOR[a], marker=MARK[a], alpha=0.45, linewidths=0, label=LABEL[a])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("nodes explored (log)"); ax.set_ylabel("time (ms, log)")
    ax.set_title("(c) Time against nodes explored", pad=24)
    legend_top(ax, 3, 2.5); [lh.set_alpha(1) for lh in ax.get_legend().legend_handles]
    ax = axs[1, 1]
    for a in EXH:
        d = df[(df.algorithm == a) & df.ok & (df.work > 0)]
        ax.scatter(d.work, d.peak_memory_bytes, s=5, color=COLOR[a], marker=MARK[a], alpha=0.45, linewidths=0, label=LABEL[a])
    ax.axhline(2 ** 31, color=GRAY, linewidth=1, linestyle="--")
    ax.text(12, 2 ** 31 * 1.6, "2 GiB budget", fontsize=7.5, color=GRAY)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("nodes explored (log)"); ax.set_ylabel("peak working memory (bytes, log)")
    ax.set_title("(d) Peak working memory against nodes explored", pad=24)
    legend_top(ax, 3, 2.5); [lh.set_alpha(1) for lh in ax.get_legend().legend_handles]
    save(fig, "F1_exhaustive_comparison")


def fig_dp(df, save):
    okd = df[df.algorithm.isin(DP) & df.ok].copy()
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9))
    ax = axs[0]
    for a in DP:
        d = okd[okd.algorithm == a]
        ax.scatter(d.nW, d.time_ms_mean, s=5, color=COLOR[a], marker=MARK[a], alpha=0.45, linewidths=0, label=LABEL[a])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("table size n·(W+1)  (log)"); ax.set_ylabel("time (ms, log)")
    ax.set_title("(a) Time against table size", pad=24)
    legend_top(ax, 2, 2.5); [lh.set_alpha(1) for lh in ax.get_legend().legend_handles]
    # (b) top-down / bottom-up time ratio vs share of states computed by top-down
    ax = axs[1]
    td = okd[okd.algorithm == "dp_td"].set_index("instance_id")
    bu = okd[okd.algorithm == "dp_bu"].set_index("instance_id")
    j = td.join(bu[["time_ms_mean"]], rsuffix="_bu", how="inner")
    j = j[j.nW > 1e5]
    share = 100 * j.work / j.nW
    ratio = j.time_ms_mean / j.time_ms_mean_bu
    ax.scatter(share, ratio, s=5, color=COLOR["dp_td"], marker=MARK["dp_td"], alpha=0.45, linewidths=0)
    ax.axhline(1, color=GRAY, linewidth=1, linestyle="--")
    ax.text(0.98, 0.5, "same speed", fontsize=7.5, color=GRAY, ha="right", va="bottom",
            transform=ax.get_yaxis_transform())
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("states computed by top-down (% of n·(W+1), log)")
    ax.set_ylabel("time top-down / time bottom-up (log)")
    ax.set_title("(b) Time ratio against share of states computed", pad=24)
    ax = axs[2]
    for a in DP:
        d = okd[okd.algorithm == a]
        ax.scatter(d.capacity, d.peak_memory_bytes / 2 ** 20, s=5, color=COLOR[a], marker=MARK[a], alpha=0.45,
                   linewidths=0, label=LABEL[a])
    ax.axhline(2048, color=GRAY, linewidth=1, linestyle="--")
    ax.text(25, 2048 * 1.5, "2 GiB budget", fontsize=7.5, color=GRAY)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("knapsack capacity W (log)"); ax.set_ylabel("peak memory (MiB, log)")
    ax.set_title("(c) Peak memory against capacity", pad=24)
    legend_top(ax, 2, 2.5); [lh.set_alpha(1) for lh in ax.get_legend().legend_handles]
    save(fig, "F2_dp_comparison")


def fig_ex_vs_dp(df, save):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, fam, title in [(axs[0], "uncorrelated", "(a) uncorrelated family (W about half the total weight)"),
                           (axs[1], "greedy_trap", "(b) greedy_trap family (W ≤ 1 000)")]:
        m = fully_solved_means(df, EXACT, fam)
        curves(ax, m, EXACT, df=df, family=fam)
        ax.set_yscale("log")
        size_axis(ax, sorted(set(m.n)) if len(m) else SIZES)
        ax.set_ylabel("median time per instance (ms, log)")
        ax.set_title(title, pad=52)
        legend_top(ax, 2)
    save(fig, "F3_exhaustive_vs_dp")


def fig_greedy(df, gsum, gf, save):
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.0))
    ax = axs[0]
    for s in GREEDY:
        ax.plot(gsum.n, gsum[f"{s}_ms"], color=COLOR[s], marker=MARK[s], linestyle=DASH[s], label=LABEL[s])
    nn = np.array(gsum.n, dtype=float)
    ref = nn * np.log2(nn)
    ax.plot(nn, ref / ref[-1] * gsum.greedy_ratio_ms.iloc[-1], color=GRAY, linewidth=1, linestyle="--",
            label="n log n (scaled)")
    ax.set_yscale("log")
    size_axis(ax, list(gsum.n))
    ax.set_ylabel("mean time per instance (ms, log)")
    ax.set_title("(a) Execution time", pad=38)
    legend_top(ax, 2)
    bw = 0.4
    for ax, x_labels, data, title, xlabel in [
            (axs[1], [str(v) for v in gsum.n], gsum, "(b) Value lost vs S3, by size", "number of items n"),
            (axs[2], [FAM_SHORT[f] for f in gf.family], gf, "(c) Value lost vs S3, by family", None)]:
        x = np.arange(len(data))
        ax.bar(x - bw / 2 - 0.01, data.greedy_value_gap_mean_pct, bw, color=COLOR["greedy_value"],
               label=LABEL["greedy_value"])
        ax.bar(x + bw / 2 + 0.01, data.greedy_weight_gap_mean_pct, bw, color=COLOR["greedy_weight"],
               label=LABEL["greedy_weight"])
        ax.set_xticks(x, x_labels, rotation=60, ha="right" if xlabel is None else "center")
        if xlabel:
            ax.set_xlabel(xlabel)
        ax.set_ylabel("mean value lost vs S3 (%)")
        ax.grid(axis="x", visible=False)
        ax.set_title(title, pad=38)
        legend_top(ax, 1)
    save(fig, "F4_greedy_comparison")


def fig_solved_share(df, save):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for a in EXACT:
        d = df[df.algorithm == a]
        s = d.groupby("n").ok.mean() * 100
        ax.plot(s.index, s.values, color=COLOR[a], marker=MARK[a], linestyle=DASH[a], label=LABEL[a])
    ax.set_ylim(-3, 103)
    size_axis(ax)
    ax.set_ylabel("tested instances solved (%)")
    ax.set_title("Share of the tested instances solved within 10 s and 2 GiB", pad=38)
    legend_top(ax, 3)
    save(fig, "F5_solved_share")
