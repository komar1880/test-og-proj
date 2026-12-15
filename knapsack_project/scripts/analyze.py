#!/usr/bin/env python3
"""
analyze.py
----------
Turns the raw benchmark CSV files into the tables and figures of the report.

  python analyze.py --raw results/raw --out results

Outputs
  results/all_results.csv          every run of every algorithm (one row per instance x algorithm)
  results/tables/*.csv  + *.md     summary tables
  results/figures/*.png            figures (300 dpi)
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figures

EXH = ["dfs_rec", "dfs_iter", "bfs"]
DP = ["dp_td", "dp_bu"]
EXACT = EXH + DP
GREEDY = ["greedy_value", "greedy_weight", "greedy_ratio"]
LABEL = {"dfs_rec": "Recursive DFS", "dfs_iter": "Iterative DFS", "bfs": "BFS",
         "dp_td": "DP top-down (memo)", "dp_bu": "DP bottom-up (table)",
         "greedy_value": "S1: highest value", "greedy_weight": "S2: lowest weight",
         "greedy_ratio": "S3: best value/weight"}
# fixed colour per entity (validated categorical slots 1-5), plus marker + dash for print
COLOR = {"dfs_rec": "#257de0", "dfs_iter": "#f47230", "bfs": "#00b894", "dp_td": "#f2a600", "dp_bu": "#ee7fac",
         "greedy_value": "#257de0", "greedy_weight": "#f47230", "greedy_ratio": "#00b894"}
MARK = {"dfs_rec": "o", "dfs_iter": "s", "bfs": "^", "dp_td": "D", "dp_bu": "v",
        "greedy_value": "o", "greedy_weight": "s", "greedy_ratio": "^"}
DASH = {"dfs_rec": "-", "dfs_iter": "--", "bfs": ":", "dp_td": "-.", "dp_bu": (0, (5, 1, 1, 1)),
        "greedy_value": "-", "greedy_weight": "--", "greedy_ratio": ":"}
FAMILIES = ["uncorrelated", "weakly_correlated", "strongly_correlated", "inverse_strongly_correlated",
            "almost_equal_weights", "subset_sum", "multiple_optima", "greedy_trap", "small_capacity",
            "large_capacity"]
FAM_SHORT = {"uncorrelated": "uncorr.", "weakly_correlated": "weakly corr.", "strongly_correlated": "strongly corr.",
             "inverse_strongly_correlated": "inverse str.", "almost_equal_weights": "almost eq. w",
             "subset_sum": "subset sum", "multiple_optima": "mult. optima", "greedy_trap": "greedy trap",
             "small_capacity": "small cap.", "large_capacity": "large cap."}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 5,
})
if any("Inter" == f.name for f in matplotlib.font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = "Inter"


# ---------------------------------------------------------------------------
def load(raw):
    frames = [pd.read_csv(f, dtype={"value": str}) for f in sorted(glob.glob(os.path.join(raw, "*_n*.csv")))
              if not os.path.basename(f).startswith("solutions") and os.path.getsize(f) > 0]
    df = pd.concat(frames, ignore_index=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["nW"] = df["n"] * (df["capacity"] + 1)
    df["ok"] = df.status == "OK"
    return df


def write_table(df, name, out, floatfmt=".4g", index=False):
    os.makedirs(os.path.join(out, "tables", ), exist_ok=True)
    df.to_csv(os.path.join(out, "tables", name + ".csv"), index=index)
    shown = df.copy()
    for c in shown.columns:
        if pd.api.types.is_numeric_dtype(shown[c]):
            shown[c] = [("" if pd.isna(x) else (f"{int(x)}" if float(x).is_integer() and abs(x) < 1e15
                         else format(float(x), floatfmt))) for x in shown[c]]
    with open(os.path.join(out, "tables", name + ".md"), "w") as f:
        f.write(shown.to_markdown(index=index))


def savefig(fig, out, name):
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figures", name + ".png"), bbox_inches="tight")
    plt.close(fig)


def fmt_ms(x):
    return np.nan if pd.isna(x) else float(x)


# ---------------------------------------------------------------------------
def status_table(df, algos):
    t = df[df.algorithm.isin(algos)].groupby(["n", "algorithm"]).status.value_counts().unstack(fill_value=0)
    for c in ["OK", "TIMEOUT", "MEMORY_LIMIT", "NOT_RUN"]:
        if c not in t:
            t[c] = 0
    t["tested"] = t[["OK", "TIMEOUT", "MEMORY_LIMIT", "NOT_RUN"]].sum(axis=1)
    return t[["tested", "OK", "TIMEOUT", "MEMORY_LIMIT", "NOT_RUN"]].reset_index()


def time_summary(df, algos):
    ok = df[df.algorithm.isin(algos) & df.ok]
    g = ok.groupby(["n", "algorithm"])
    return g.agg(solved=("instance_id", "size"), mean_ms=("time_ms_mean", "mean"),
                 median_ms=("time_ms_mean", "median"), max_ms=("time_ms_mean", "max"),
                 mean_work=("work", "mean"), mean_mem_bytes=("peak_memory_bytes", "mean"),
                 max_mem_bytes=("peak_memory_bytes", "max")).reset_index()


def common_instances(df, algos):
    """instances solved (OK) by every algorithm in `algos`"""
    ok = df[df.algorithm.isin(algos) & df.ok]
    c = ok.groupby("instance_id").algorithm.nunique()
    return set(c[c == len(algos)].index)


def largest_solved(df, algos):
    rows = []
    for a in algos:
        d = df[df.algorithm == a]
        for fam in FAMILIES + ["ALL"]:
            dd = d if fam == "ALL" else d[d.family == fam]
            okn = dd[dd.ok].n
            # largest n at which EVERY tested instance of the group was solved
            full = [n for n, g in dd[dd.status != "NOT_RUN"].groupby("n") if g.ok.all()]
            rows.append(dict(algorithm=a, family=fam, largest_n_any=okn.max() if len(okn) else np.nan,
                             largest_n_all=max(full) if full else np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def line_plot(ax, data, algos, x, y, ylabel, xlabel="number of items n", logx=True, logy=True, label_ends=True):
    for a in algos:
        d = data[data.algorithm == a].sort_values(x)
        if d.empty:
            continue
        ax.plot(d[x], d[y], color=COLOR[a], marker=MARK[a], linestyle=DASH[a], label=LABEL[a])
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = a.out
    df = load(a.raw)
    save = lambda fig, name: savefig(fig, out, name)
    df.to_csv(os.path.join(out, "all_results.csv"), index=False)
    print("rows:", len(df), " invalid solutions:", int((df.valid == 0).sum()))

    # ===================== correctness =====================
    ex = df[df.algorithm.isin(EXACT) & df.ok]
    piv = ex.pivot_table(index="instance_id", columns="algorithm", values="value", aggfunc="first")
    piv["k"] = piv[EXACT].notna().sum(axis=1) if set(EXACT) <= set(piv.columns) else piv.notna().sum(axis=1)
    multi = piv[piv.k >= 2]
    agree = multi[[c for c in EXACT if c in multi]].nunique(axis=1) == 1
    corr = pd.DataFrame([dict(instances_solved_by_2plus_exact_algos=len(multi), all_values_equal=int(agree.sum()),
                              disagreements=int((~agree).sum()),
                              invalid_solutions=int((df.valid == 0).sum()))])
    write_table(corr, "T0_correctness", out)

    # item sets (needs the solutions files)
    sol_files = sorted(glob.glob(os.path.join(a.raw, "solutions_exhaustive_*.csv")) +
                       glob.glob(os.path.join(a.raw, "solutions_dp_*.csv")))
    if sol_files:
        sol = pd.concat([pd.read_csv(f, dtype=str) for f in sol_files if os.path.getsize(f) > 0])
        sp = sol.pivot_table(index="instance_id", columns="algorithm", values="items", aggfunc="first")
        rows = []
        for x, y in [("dfs_rec", "dfs_iter"), ("dfs_rec", "bfs"), ("dfs_rec", "dp_td"), ("dfs_rec", "dp_bu"),
                     ("dp_td", "dp_bu")]:
            if x in sp and y in sp:
                both = sp[[x, y]].dropna()
                rows.append(dict(pair=f"{LABEL[x]} vs {LABEL[y]}", instances=len(both),
                                 same_item_set=int((both[x] == both[y]).sum()),
                                 same_item_set_pct=100 * (both[x] == both[y]).mean() if len(both) else np.nan))
        write_table(pd.DataFrame(rows), "T0b_same_item_sets", out, floatfmt=".1f")

    # ===================== exhaustive =====================
    st = status_table(df, EXH)
    write_table(st, "T1_exhaustive_status", out)
    ts = time_summary(df, EXH)
    write_table(ts, "T2_exhaustive_times", out)
    # per family at n=30 (where the families differ the most)
    for n in [20, 30]:
        d = df[(df.n == n) & df.algorithm.isin(EXH)]
        pf = d.groupby(["family", "algorithm"]).agg(
            solved=("ok", "sum"), tested=("ok", "size"),
            mean_ms=("time_ms_mean", lambda s: s[d.loc[s.index, "ok"]].mean()),
            mean_nodes=("work", lambda s: s[d.loc[s.index, "ok"]].mean())).reset_index()
        write_table(pf, f"T3_exhaustive_by_family_n{n}", out)

    # common instances -> fair comparison of the three algorithms
    rows = []
    for n, g in df[df.algorithm.isin(EXH)].groupby("n"):
        com = common_instances(g, EXH)
        if not com:
            continue
        gg = g[g.instance_id.isin(com)]
        r = dict(n=n, common_instances=len(com))
        for alg in EXH:
            q = gg[gg.algorithm == alg]
            r[f"{alg}_mean_ms"] = q.time_ms_mean.mean()
            r[f"{alg}_mean_mem_B"] = q.peak_memory_bytes.mean()
        r["mean_nodes"] = gg[gg.algorithm == "dfs_rec"].work.mean()
        r["iter_over_rec"] = r["dfs_iter_mean_ms"] / r["dfs_rec_mean_ms"]
        r["bfs_over_rec"] = r["bfs_mean_ms"] / r["dfs_rec_mean_ms"]
        rows.append(r)
    exc = pd.DataFrame(rows)
    write_table(exc, "T4_exhaustive_common", out)

    # ns per node
    okx = df[df.algorithm.isin(EXH) & df.ok & (df.work > 1e6)].copy()
    okx["ns_per_node"] = okx.time_ms_mean * 1e6 / okx.work
    write_table(okx.groupby("algorithm").ns_per_node.describe()[["count", "mean", "50%", "min", "max"]].reset_index(),
                "T5_exhaustive_ns_per_node", out)

    figures.fig_exhaustive(df, save)
    figures.fig_solved_share(df, save)

    # ===================== dynamic programming =====================
    write_table(status_table(df, DP), "T6_dp_status", out)
    write_table(time_summary(df, DP), "T7_dp_times", out)
    rows = []
    for n, g in df[df.algorithm.isin(DP)].groupby("n"):
        com = common_instances(g, DP)
        if not com:
            continue
        gg = g[g.instance_id.isin(com)]
        td, bu = gg[gg.algorithm == "dp_td"].set_index("instance_id"), gg[gg.algorithm == "dp_bu"].set_index("instance_id")
        rows.append(dict(n=n, common_instances=len(com), mean_capacity=bu.capacity.mean(),
                         td_mean_ms=td.time_ms_mean.mean(), bu_mean_ms=bu.time_ms_mean.mean(),
                         td_faster_pct=100 * (td.time_ms_mean < bu.time_ms_mean.loc[td.index]).mean(),
                         td_states_pct=100 * (td.work / (td.n * (td.capacity + 1))).mean(),
                         td_mem_MB=td.peak_memory_bytes.mean() / 2**20, bu_mem_MB=bu.peak_memory_bytes.mean() / 2**20))
    dpc = pd.DataFrame(rows)
    write_table(dpc, "T8_dp_common", out)
    # by family at a mid size
    for n in [100, 1000]:
        d = df[(df.n == n) & df.algorithm.isin(DP)]
        if d.empty:
            continue
        rows = []
        for fam, g in d.groupby("family"):
            td, bu = g[(g.algorithm == "dp_td")], g[(g.algorithm == "dp_bu")]
            rows.append(dict(family=fam, mean_capacity=g.capacity.mean(),
                             td_solved=f"{int(td.ok.sum())}/{len(td)}", bu_solved=f"{int(bu.ok.sum())}/{len(bu)}",
                             td_mean_ms=td[td.ok].time_ms_mean.mean(), bu_mean_ms=bu[bu.ok].time_ms_mean.mean(),
                             td_states_pct=100 * (td[td.ok].work / td[td.ok].nW).mean()))
        write_table(pd.DataFrame(rows), f"T9_dp_by_family_n{n}", out)
    okd = df[df.algorithm.isin(DP) & df.ok].copy()
    okd["ns_per_cell"] = okd.time_ms_mean * 1e6 / okd.nW
    write_table(okd[okd.nW > 1e6].groupby("algorithm").ns_per_cell.describe()[["count", "mean", "50%", "min", "max"]]
                .reset_index(), "T10_dp_ns_per_cell", out)

    figures.fig_dp(df, save)

    # ===================== exhaustive vs DP =====================
    rows = []
    for n, g in df[df.algorithm.isin(EXACT)].groupby("n"):
        com = common_instances(g, EXACT)
        r = dict(n=n, common_instances=len(com))
        gg = g[g.instance_id.isin(com)]
        for alg in EXACT:
            q = gg[gg.algorithm == alg]
            r[f"{alg}_ms"] = q.time_ms_mean.mean() if len(q) else np.nan
            r[f"{alg}_MB"] = q.peak_memory_bytes.mean() / 2**20 if len(q) else np.nan
        rows.append(r)
    evd = pd.DataFrame(rows)
    write_table(evd, "T11_exhaustive_vs_dp_common", out)
    figures.fig_ex_vs_dp(df, save)

    # ===================== greedy =====================
    gr = df[df.algorithm.isin(GREEDY)].copy()
    gp = gr.pivot_table(index=["instance_id", "family", "n"], columns="algorithm", values="value").reset_index()
    for s in GREEDY:
        gp[f"gap_{s}"] = 100 * (gp["greedy_ratio"] - gp[s]) / gp["greedy_ratio"]
    eps = 1e-6
    rows = []
    for n, g in gp.groupby("n"):
        t = gr[gr.n == n]
        r = dict(n=n, instances=len(g))
        for s in GREEDY:
            r[f"{s}_ms"] = t[t.algorithm == s].time_ms_mean.mean()
        for s in ["greedy_value", "greedy_weight"]:
            r[f"{s}_gap_mean_pct"] = g[f"gap_{s}"].mean()
            r[f"{s}_gap_max_pct"] = g[f"gap_{s}"].max()
            r[f"{s}_optimal_pct"] = 100 * (g[f"gap_{s}"] <= eps).mean()
        r["all_three_equal_pct"] = 100 * ((g.gap_greedy_value <= eps) & (g.gap_greedy_weight <= eps)).mean()
        r["ratio_best_pct"] = 100 * ((g.greedy_ratio >= g.greedy_value - eps) & (g.greedy_ratio >= g.greedy_weight - eps)).mean()
        rows.append(r)
    gsum = pd.DataFrame(rows)
    write_table(gsum, "T12_greedy_by_n", out)
    gf = gp.groupby("family").agg(**{f"{s}_gap_mean_pct": (f"gap_{s}", "mean") for s in ["greedy_value", "greedy_weight"]},
                                  **{f"{s}_gap_max_pct": (f"gap_{s}", "max") for s in ["greedy_value", "greedy_weight"]}
                                  ).reindex(FAMILIES).reset_index()
    write_table(gf, "T13_greedy_by_family", out)

    # fractional optimum vs 0/1 optimum (LP relaxation bound)
    best01 = df[df.algorithm.isin(EXACT) & df.ok].groupby("instance_id").value.max()
    rel = gp.set_index("instance_id").join(best01.rename("opt01"), how="inner")
    rel = rel[rel.opt01 > 0]          # instances where nothing fits (optimum 0) have no relative gap
    rel["frac_over_01_pct"] = 100 * (rel.greedy_ratio - rel.opt01) / rel.opt01
    rel["s1_vs_01"] = rel.greedy_value - rel.opt01
    write_table(rel.groupby("n").agg(instances=("opt01", "size"), mean_gap_pct=("frac_over_01_pct", "mean"),
                                     max_gap_pct=("frac_over_01_pct", "max")).reset_index(),
                "T14_fractional_vs_01", out)

    figures.fig_greedy(df, gsum, gf, save)

    # ===================== largest solvable =====================
    write_table(largest_solved(df, EXACT), "T15_largest_solved", out)
    print("analysis written to", out)


if __name__ == "__main__":
    main()
