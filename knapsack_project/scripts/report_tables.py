#!/usr/bin/env python3
"""Builds the LaTeX tables of the report and prints the numbers quoted in the text.

usage: report_tables.py RESULTS_DIR RAW_DIR OUT_TABLE_DIR
(example: python report_tables.py results results/raw report/tables)
"""
import glob
import math
import os
import sys

import numpy as np
import pandas as pd

RES, RAW, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(os.path.join(RES, "all_results.csv"))
df["ok"] = df.status == "OK"
EXH = ["dfs_rec", "dfs_iter", "bfs"]
DP = ["dp_td", "dp_bu"]
EXACT = EXH + DP
GR = ["greedy_value", "greedy_weight", "greedy_ratio"]
NAME = {"dfs_rec": "Recursive DFS", "dfs_iter": "Iterative DFS", "bfs": "BFS", "dp_td": "DP top-down",
        "dp_bu": "DP bottom-up", "greedy_value": "S1", "greedy_weight": "S2", "greedy_ratio": "S3"}
SIZES = sorted(df.n.unique())
FAMS = ["uncorrelated", "weakly_correlated", "strongly_correlated", "inverse_strongly_correlated",
        "almost_equal_weights", "subset_sum", "multiple_optima", "greedy_trap", "small_capacity", "large_capacity"]
facts = []


def fact(k, v):
    facts.append(f"{k}: {v}")


def num(x, sig=3):
    """number with `sig` significant digits, thin-space thousands, for LaTeX"""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    x = float(x)
    if x == 0:
        return "0"
    d = sig - int(math.floor(math.log10(abs(x)))) - 1
    d = max(d, 0)
    s = f"{round(x, d):.{d}f}"
    if d == 0:
        return r"\num{" + s + "}"
    return r"\num{" + s + "}"


def integer(x):
    return r"\num{" + str(int(round(x))) + "}"


def pct(x, d=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x:.{d}f}"


def mem(b):
    if b is None or (isinstance(b, float) and math.isnan(b)):
        return "--"
    b = float(b)
    for unit, f in [("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)]:
        if b >= f:
            return num(b / f) + r"\," + unit
    return integer(b) + r"\,B"


def big(x):
    """1.07 million / 1.13 billion style"""
    x = float(x)
    if x >= 1e9:
        return num(x / 1e9) + r"$\times10^{9}$"
    if x >= 1e6:
        return num(x / 1e6) + r"$\times10^{6}$"
    return integer(x)


def write(name, s):
    with open(os.path.join(OUT, name + ".tex"), "w") as f:
        f.write(s)


def fam_tt(f):
    return r"\fname{" + f + "}"


ok = df[df.ok]

# ---------------------------------------------------------------- overview of mean times
rows = []
for n in SIZES:
    cells = [r"\num{%d}" % n]
    for a in EXACT + GR:
        d = df[(df.n == n) & (df.algorithm == a)]
        s = d[d.ok]
        if len(s) == 0:
            cells.append("--")
            continue
        c = num(s.time_ms_mean.mean())
        if len(s) < len(d):
            c += r"$^{*}$"
        cells.append(c)
    rows.append(" & ".join(cells) + r" \\")
write("overview_times", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- exhaustive status per size
rows = []
done_collapse = False
for n in SIZES:
    d = df[(df.n == n) & df.algorithm.isin(EXH)]
    cnt = {a: d[d.algorithm == a].status.value_counts() for a in EXH}
    tested = len(d[d.algorithm == "dfs_rec"])
    if n >= 100:
        if done_collapse:
            continue
        # check that every size >= 100 has the same pattern
        pat = set()
        for m in [x for x in SIZES if x >= 100]:
            dm = df[(df.n == m) & df.algorithm.isin(EXH)]
            pat.add(tuple(tuple(sorted(dm[dm.algorithm == a].status.value_counts().items())) for a in EXH))
        fact("exhaustive pattern n>=100 identical", len(pat) == 1)
        label = r"\num{100} to \num{10000}"
        done_collapse = True
    else:
        label = r"\num{%d}" % n
    cells = [label, integer(tested)]
    for a in EXH:
        c = cnt[a]
        cells += [str(int(c.get(k, 0))) for k in ["OK", "TIMEOUT", "MEMORY_LIMIT", "NOT_RUN"]]
    rows.append(" & ".join(cells) + r" \\")
write("ex_status", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- exhaustive time/memory n = 10, 20, 30
rows = []
for n in [10, 20, 30]:
    for i, a in enumerate(EXH):
        s = ok[(ok.n == n) & (ok.algorithm == a)]
        first = r"\multirow{3}{*}{\num{%d}}" % n if i == 0 else ""
        rows.append(" & ".join([first, NAME[a], integer(len(s)), num(s.time_ms_mean.mean()),
                                big(s.work.mean()), mem(s.peak_memory_bytes.mean())]) + r" \\")
    if n != 30:
        rows.append(r"\midrule")
write("ex_time", "\n".join(rows) + "\n")
for n in [10, 20, 30]:
    for a in EXH:
        s = ok[(ok.n == n) & (ok.algorithm == a)]
        fact(f"ex n={n} {a}", f"solved={len(s)} mean_ms={s.time_ms_mean.mean():.5g} nodes={s.work.mean():.5g} "
                              f"mem={s.peak_memory_bytes.mean():.5g} maxms={s.time_ms_mean.max():.5g}")

# ---------------------------------------------------------------- exhaustive per family at n=20 and 30
rows = []
for fam in ["large_capacity", "almost_equal_weights", "subset_sum", "uncorrelated", "strongly_correlated",
            "weakly_correlated", "inverse_strongly_correlated", "multiple_optima", "small_capacity", "greedy_trap"]:
    cells = [fam_tt(fam)]
    for n in [20, 30]:
        d = df[(df.n == n) & (df.family == fam)]
        nodes = d[(d.algorithm == "dfs_rec") & d.ok].work.mean()
        cells.append(big(nodes))
        ts = []
        for a in EXH:
            s = d[(d.algorithm == a)]
            if s.ok.all():
                ts.append(num(s.time_ms_mean.mean()))
            elif s.ok.any():
                ts.append(num(s[s.ok].time_ms_mean.mean()) + "$^{*}$")
            else:
                st = s.status.mode().iloc[0]
                ts.append({"MEMORY_LIMIT": "ML", "TIMEOUT": "TO"}.get(st, st))
        cells.append(" / ".join(ts))
    rows.append(" & ".join(cells) + r" \\")
write("ex_family", "\n".join(rows) + "\n")

# ns per node
okx = ok[ok.algorithm.isin(EXH) & (ok.work > 1e6)].copy()
okx["ns"] = okx.time_ms_mean * 1e6 / okx.work
for a in EXH:
    s = okx[okx.algorithm == a].ns
    fact(f"ns/node {a}", f"median={s.median():.3g} count={len(s)} min={s.min():.3g} max={s.max():.3g}")
# growth factors
for a in EXH:
    m = {n: ok[(ok.n == n) & (ok.algorithm == a)] for n in [10, 20, 30]}
    fact(f"growth {a}", f"nodes 10->20 x{m[20].work.mean() / m[10].work.mean():.4g} time x{m[20].time_ms_mean.mean() / m[10].time_ms_mean.mean():.4g}; "
                        f"20->30 nodes x{m[30].work.mean() / m[20].work.mean():.4g} time x{m[30].time_ms_mean.mean() / m[20].time_ms_mean.mean():.4g}")
# iter/rec ratio per size on common instances
r = []
for n in SIZES:
    d = ok[(ok.n == n) & ok.algorithm.isin(["dfs_rec", "dfs_iter"])]
    p = d.pivot_table(index="instance_id", columns="algorithm", values="time_ms_mean").dropna()
    if len(p):
        r.append((n, p.dfs_iter.mean() / p.dfs_rec.mean()))
fact("iter/rec ratio of means by n", ", ".join(f"{n}:{x:.2f}" for n, x in r))
rb = []
for n in SIZES:
    d = ok[(ok.n == n) & ok.algorithm.isin(["dfs_rec", "bfs"])]
    p = d.pivot_table(index="instance_id", columns="algorithm", values="time_ms_mean").dropna()
    if len(p):
        rb.append((n, p.bfs.mean() / p.dfs_rec.mean()))
fact("bfs/rec ratio of means by n", ", ".join(f"{n}:{x:.2f}" for n, x in rb))
x = df[(df.n == 30) & (df.algorithm == "bfs") & (df.status == "MEMORY_LIMIT")]
fact("bfs memlimit n=30 time ms", f"mean={x.time_ms_mean.mean():.0f} min={x.time_ms_mean.min():.0f} max={x.time_ms_mean.max():.0f} count={len(x)}")
y = ok[ok.algorithm == "dfs_rec"]
v = (y.peak_memory_bytes - 2 * y.n) / (y.n + 1)
fact("rec stack bytes/level", f"min={v.min():.1f} max={v.max():.1f}; at n=10000: {v[y.n == 10000].mean():.1f}")
for n in [50, 10000]:
    for a in EXH:
        s = ok[(ok.n == n) & (ok.algorithm == a)]
        fact(f"ex n={n} {a}", f"solved={len(s)} max_mem={s.peak_memory_bytes.max():.6g} mean_ms={s.time_ms_mean.mean():.4g} "
                              f"fams={s.family.value_counts().to_dict()}")

# ---------------------------------------------------------------- DP per size
rows = []
for n in SIZES:
    d = df[(df.n == n) & df.algorithm.isin(DP)]
    td_all, bu_all = d[d.algorithm == "dp_td"], d[d.algorithm == "dp_bu"]
    both = set(td_all[td_all.ok].instance_id) & set(bu_all[bu_all.ok].instance_id)
    td = td_all[td_all.instance_id.isin(both)].set_index("instance_id")
    bu = bu_all[bu_all.instance_id.isin(both)].set_index("instance_id").loc[td.index]
    tested = len(td_all)
    st_td = td_all.status.value_counts().to_dict()
    st_bu = bu_all.status.value_counts().to_dict()
    fact(f"dp n={n}", f"tested={tested} td={st_td} bu={st_bu} both={len(both)}")
    if len(both) == 0:
        continue
    states = 100 * (td.work / (td.n * (td.capacity + 1))).mean()
    bu_faster = 100 * (bu.time_ms_mean < td.time_ms_mean).mean()
    ml = int(st_bu.get("MEMORY_LIMIT", 0))
    to = int(st_td.get("TIMEOUT", 0)) + int(st_bu.get("TIMEOUT", 0))
    rows.append(" & ".join([r"\num{%d}" % n, integer(tested), integer(len(both)), integer(ml),
                            integer(bu.capacity.mean()), num(td.time_ms_mean.mean()), num(bu.time_ms_mean.mean()),
                            num(td.time_ms_mean.mean() / bu.time_ms_mean.mean(), 2), pct(bu_faster, 0),
                            pct(states, 1), num(bu.peak_memory_bytes.mean() / 2**20)]) + r" \\")
    fact(f"dp n={n} detail", f"W={bu.capacity.mean():.6g} td={td.time_ms_mean.mean():.5g} bu={bu.time_ms_mean.mean():.5g} "
                             f"ratio={td.time_ms_mean.mean() / bu.time_ms_mean.mean():.3g} bu_faster={bu_faster:.2f}% "
                             f"td_faster={100 * (td.time_ms_mean < bu.time_ms_mean).mean():.2f}% states={states:.2f}% "
                             f"tableMiB={bu.peak_memory_bytes.mean() / 2**20:.4g} timeouts={to} "
                             f"solved_fams={pd.Series([f for f in td.family]).value_counts().to_dict() if n >= 1600 else ''}")
write("dp_size", "\n".join(rows) + "\n")

# DP per family at n = 1000
for N in [1000]:
    rows = []
    d = df[(df.n == N) & df.algorithm.isin(DP)]
    order = d[d.algorithm == "dp_bu"].groupby("family").capacity.mean().sort_values(ascending=False).index
    for fam in order:
        g = d[d.family == fam]
        td, bu = g[(g.algorithm == "dp_td") & g.ok], g[(g.algorithm == "dp_bu") & g.ok]
        tested = len(g[g.algorithm == "dp_bu"])
        st = 100 * (td.work / (td.n * (td.capacity + 1))).mean()
        rows.append(" & ".join([fam_tt(fam), integer(g[g.algorithm == "dp_bu"].capacity.mean()),
                                f"{len(td)}/{tested}", num(td.time_ms_mean.mean()), num(bu.time_ms_mean.mean()),
                                pct(st, 2 if st < 1 else 1)]) + r" \\")
        fact(f"dp n={N} {fam}", f"W={g.capacity.mean():.6g} td={td.time_ms_mean.mean():.5g} bu={bu.time_ms_mean.mean():.5g} "
                                f"states={st:.3f}% solved td={len(td)} bu={len(bu)} of {tested} "
                                f"bu_mem={bu.peak_memory_bytes.mean():.4g}")
    write(f"dp_family_n{N}", "\n".join(rows) + "\n")

okd = ok[ok.algorithm.isin(DP)].copy()
okd["nW"] = okd.n * (okd.capacity + 1)
okd["ns_cell"] = okd.time_ms_mean * 1e6 / okd.nW
okd["ns_state"] = okd.time_ms_mean * 1e6 / okd.work.clip(lower=1)
for n in SIZES:
    b = okd[(okd.algorithm == "dp_bu") & (okd.n == n) & (okd.nW > 1e6)]
    t = okd[(okd.algorithm == "dp_td") & (okd.n == n) & (okd.work > 1e6)]
    if len(b) or len(t):
        fact(f"dp cost n={n}", f"bu ns/cell median={b.ns_cell.median():.3g} (count {len(b)}); td ns/state median={t.ns_state.median():.3g} (count {len(t)})")
b = okd[okd.algorithm == "dp_bu"]
fact("bu max time", f"{b.time_ms_mean.max():.5g} ms at {b.loc[b.time_ms_mean.idxmax(), 'instance_id']}")
t = okd[okd.algorithm == "dp_td"]
fact("td max time", f"{t.time_ms_mean.max():.5g} ms at {t.loc[t.time_ms_mean.idxmax(), 'instance_id']} n={t.loc[t.time_ms_mean.idxmax(), 'n']}")
fact("bu max mem MiB", f"{b.peak_memory_bytes.max() / 2**20:.5g}")
# share threshold where top-down wins
td = okd[okd.algorithm == "dp_td"].set_index("instance_id")
bu = okd[okd.algorithm == "dp_bu"].set_index("instance_id")
j = td.join(bu[["time_ms_mean"]], rsuffix="_bu", how="inner")
j["share"] = 100 * j.work / j.nW
j["ratio"] = j.time_ms_mean / j.time_ms_mean_bu
jj = j[j.nW > 1e5]
for lo, hi in [(0, 1), (1, 5), (5, 10), (10, 20), (20, 50), (50, 101)]:
    s = jj[(jj.share >= lo) & (jj.share < hi)]
    if len(s):
        fact(f"td/bu ratio share {lo}-{hi}%", f"count={len(s)} median={s.ratio.median():.3g} min={s.ratio.min():.3g} max={s.ratio.max():.3g} td_faster={100 * (s.ratio < 1).mean():.1f}%")
fact("td/bu ratio overall", f"max={jj.ratio.max():.3g}; share>=10%: p5={jj[jj.share >= 10].ratio.quantile(.05):.3g} p95={jj[jj.share >= 10].ratio.quantile(.95):.3g}")
# memory limit sizes at n = 10000
ml = df[(df.n == 10000) & (df.algorithm == "dp_bu") & (df.status == "MEMORY_LIMIT")]
need = (ml.n + 1) * (ml.capacity + 1) * 4 / 2**30
fact("n=10000 DP memory needed GiB", f"min={need.min():.3g} max={need.max():.3g} count={len(ml)}; median W={df[df.n == 10000].capacity.median():.0f}")
for n in [1600, 2500, 4000]:
    ml = df[(df.n == n) & (df.algorithm == "dp_bu") & (df.status == "MEMORY_LIMIT")]
    need = (ml.n + 1) * (ml.capacity + 1) * 4 / 2**30
    fact(f"n={n} DP memory needed GiB", f"min={need.min():.3g} max={need.max():.3g} count={len(ml)}")
fact("DP timeouts total", int((df.algorithm.isin(DP) & (df.status == "TIMEOUT")).sum()))

# ---------------------------------------------------------------- exhaustive vs DP (n = 10, 20, 30)
rows = []
algs4 = ["dfs_rec", "dfs_iter", "dp_td", "dp_bu"]
for n in [10, 20, 30]:
    g = ok[(ok.n == n) & ok.algorithm.isin(algs4)]
    c = g.groupby("instance_id").algorithm.nunique()
    ids = c[c == 4].index
    g = g[g.instance_id.isin(ids)]
    cells = [r"\num{%d}" % n, integer(len(ids))]
    for a in algs4:
        s = g[g.algorithm == a]
        cells.append(num(s.time_ms_mean.mean()) + " / " + mem(s.peak_memory_bytes.mean()))
    p = g.pivot_table(index="instance_id", columns="algorithm", values="time_ms_mean")
    sp = (p.dfs_rec / p.dp_bu)
    cells.append(pct(100 * (sp < 1).mean(), 1))
    rows.append(" & ".join(cells) + r" \\")
    fact(f"exh vs dp n={n}", f"common={len(ids)} median dfs_rec/dp_bu={sp.median():.4g} dfs_faster={100 * (sp < 1).mean():.1f}%")
    m = g.groupby("algorithm").peak_memory_bytes.mean()
    fact(f"exh vs dp mem n={n}", f"dp/dfs ratios: bu/rec={m.dp_bu / m.dfs_rec:.4g} bu/iter={m.dp_bu / m.dfs_iter:.4g} td/rec={m.dp_td / m.dfs_rec:.4g} td/iter={m.dp_td / m.dfs_iter:.4g}")
write("ex_vs_dp", "\n".join(rows) + "\n")
gt = ok[(ok.family == "greedy_trap") & ok.algorithm.isin(["dfs_rec", "dp_bu", "dp_td"]) & (ok.replicate <= 10)]
p = gt.groupby(["n", "algorithm"]).time_ms_mean.median().unstack()
fact("greedy_trap medians (rep<=10)", p.round(4).to_string().replace("\n", " | "))

# ---------------------------------------------------------------- greedy
gr = df[df.algorithm.isin(GR)]
gp = gr.pivot_table(index=["instance_id", "family", "n"], columns="algorithm", values="value").reset_index()
for s in GR:
    gp["gap_" + s] = 100 * (gp.greedy_ratio - gp[s]) / gp.greedy_ratio
eps = 1e-6
rows = []
for n in SIZES:
    g = gp[gp.n == n]
    t = gr[gr.n == n]
    tm = {s: t[t.algorithm == s].time_ms_mean.mean() for s in GR}
    cells = [r"\num{%d}" % n] + [num(tm[s] * 1000) for s in GR]
    for s in ["greedy_value", "greedy_weight"]:
        cells += [pct(g["gap_" + s].mean(), 1), pct(g["gap_" + s].max(), 1), pct(100 * (g["gap_" + s] <= eps).mean(), 1)]
    cells.append(pct(100 * ((g.gap_greedy_value <= eps) & (g.gap_greedy_weight <= eps)).mean(), 1))
    rows.append(" & ".join(cells) + r" \\")
    fact(f"greedy n={n}", f"times us={[round(tm[s] * 1000, 4) for s in GR]} spread={max(tm.values()) / min(tm.values()):.3f} "
                          f"S3 best={100 * ((g.greedy_ratio >= g.greedy_value - eps) & (g.greedy_ratio >= g.greedy_weight - eps)).mean():.1f}%")
write("greedy_size", "\n".join(rows) + "\n")
fact("greedy overall", f"S1 mean range {gp.groupby('n').gap_greedy_value.mean().min():.3f}-{gp.groupby('n').gap_greedy_value.mean().max():.3f} max {gp.gap_greedy_value.max():.2f}; "
                       f"S2 mean range {gp.groupby('n').gap_greedy_weight.mean().min():.3f}-{gp.groupby('n').gap_greedy_weight.mean().max():.3f} max {gp.gap_greedy_weight.max():.2f}; "
                       f"all equal {100 * ((gp.gap_greedy_value <= eps) & (gp.gap_greedy_weight <= eps)).mean():.2f}%; "
                       f"S3 never beaten {((gp.greedy_ratio >= gp.greedy_value - eps) & (gp.greedy_ratio >= gp.greedy_weight - eps)).all()}")
rows = []
WHY = {"small_capacity": "few items fit, so a wrong first choice costs a lot",
       "almost_equal_weights": "near-equal weights: order by value close to order by ratio",
       "inverse_strongly_correlated": r"$w_i=v_i+100$: ratio grows with $v_i$, so S1 = S3",
       "strongly_correlated": r"$v_i=w_i+100$: ratio falls with $w_i$, so S2 = S3",
       "uncorrelated": r"no relation between $v_i$ and $w_i$",
       "weakly_correlated": r"$v_i$ close to $w_i$: ratios near 1",
       "large_capacity": "almost every item fits",
       "greedy_trap": "built against the 0/1 greedy, not the fractional one",
       "subset_sum": r"$v_i=w_i$: every ratio is 1",
       "multiple_optima": "identical items: every order is the same"}
gf = gp.groupby("family").agg(s1m=("gap_greedy_value", "mean"), s1x=("gap_greedy_value", "max"),
                              s2m=("gap_greedy_weight", "mean"), s2x=("gap_greedy_weight", "max"),
                              cnt=("n", "size"))
gf = gf.sort_values(["s1m", "s2m"], ascending=False)
for fam, r in gf.iterrows():
    rows.append(" & ".join([fam_tt(fam), pct(r.s1m, 2 if r.s1m < 1 else 1), pct(r.s1x, 1), pct(r.s2m, 2 if r.s2m < 1 else 1),
                            pct(r.s2x, 1), WHY[fam]]) + r" \\")
write("greedy_family", "\n".join(rows) + "\n")
fact("greedy family counts", gf.cnt.to_dict())
for fam, r in gf.iterrows():
    fact(f"greedy fam {fam}", f"S1 {r.s1m:.4f}/{r.s1x:.3f} S2 {r.s2m:.4f}/{r.s2x:.3f}")

# fractional vs 0/1
best01 = ok[ok.algorithm.isin(EXACT)].groupby("instance_id").value.max()
rel = gp.set_index("instance_id").join(best01.rename("opt"), how="inner")
rel = rel[rel.opt > 0]
rel["gap"] = 100 * (rel.greedy_ratio - rel.opt) / rel.opt
fact("frac vs 01 by n", rel.groupby("n").gap.agg(["size", "mean", "max"]).round(4).to_string().replace("\n", " | "))
fact("frac vs 01 n<=1000 general families", rel[~rel.family.isin(["greedy_trap"])].groupby("n").gap.mean().round(4).to_dict())

# ---------------------------------------------------------------- largest solved
rows = []
gen = [f for f in FAMS if f not in ("small_capacity", "greedy_trap")]
for a in EXACT + GR:
    d = df[df.algorithm == a]

    def largest_all(dd):
        full = [n for n, g in dd[dd.status != "NOT_RUN"].groupby("n") if g.ok.all()]
        return max(full) if full else None

    def largest_any(dd):
        s = dd[dd.ok].n
        return s.max() if len(s) else None

    out = []
    for fams in [gen, ["small_capacity"], ["greedy_trap"]]:
        dd = d[d.family.isin(fams)]
        la, ly = largest_all(dd), largest_any(dd)
        txt = r"\num{%d}" % la if la else "--"
        if ly and la and ly > la:
            # share solved at the first size above la where some instances were still solved
            nxt = dd[dd.ok & (dd.n > la)].n.min()
            g = dd[(dd.n == nxt) & (dd.status != "NOT_RUN")]
            txt += r" (%d/%d at \num{%d})" % (g.ok.sum(), len(g), nxt)
        out.append(txt)
    fact(f"largest {a}", out)
    rows.append((a, out))
with open(os.path.join(OUT, "largest_raw.txt"), "w") as f:
    for a, o in rows:
        f.write(f"{a}: {o}\n")

# ---------------------------------------------------------------- certification
ver = []
VER_FILES = {}
for d in (RAW, RES):            # verify_independent.py writes into the raw folder; copies may be in results/
    for f in glob.glob(os.path.join(d, "verification*.csv")):
        VER_FILES[os.path.basename(f)] = f
for f in VER_FILES.values():
    if os.path.basename(f) in ("verification_small.csv", "verification_large.csv"):
        continue
    ver.append(pd.read_csv(f))
if ver:
    v = pd.concat(ver, ignore_index=True)
    v = v[v.method != "milp_time_limit"].assign(match=lambda x: x.match.astype(bool))
    for m, g in v.groupby("method"):
        fact(f"verification {m}", f"instances={g.instance_id.nunique()} comparisons={len(g)} mismatches={(~g.match).sum()} sizes={sorted(g.n.unique())}")
    allv = pd.concat([pd.read_csv(f) for f in VER_FILES.values()
                      if os.path.basename(f) not in ("verification_small.csv", "verification_large.csv")])
    fact("milp time limit", int((allv.method == "milp_time_limit").sum()))

# correctness across exact algorithms
ex = ok[ok.algorithm.isin(EXACT)]
piv = ex.pivot_table(index="instance_id", columns="algorithm", values="value", aggfunc="first")
k = piv.notna().sum(axis=1)
multi = piv[k >= 2]
agree = multi.nunique(axis=1) == 1
fact("exact agreement", f"instances solved by >=2 exact={len(multi)} disagreements={(~agree).sum()} invalid={(df.valid == 0).sum()} rows={len(df)} completed={df.ok.sum() + len(gr)}")
fact("instances solved by at least one exact", int((k >= 1).sum()))
# item sets
sol_files = sorted(glob.glob(os.path.join(RAW, "solutions_exhaustive_*.csv")) + glob.glob(os.path.join(RAW, "solutions_dp_*.csv")))
sol = pd.concat([pd.read_csv(f, dtype=str) for f in sol_files if os.path.getsize(f) > 0])
sp = sol.pivot_table(index="instance_id", columns="algorithm", values="items", aggfunc="first")
for x, y in [("dfs_rec", "dfs_iter"), ("dfs_rec", "bfs"), ("dfs_rec", "dp_td"), ("dfs_rec", "dp_bu"), ("dp_td", "dp_bu")]:
    both = sp[[x, y]].dropna()
    fact(f"same items {x} vs {y}", f"{len(both)} instances, same={100 * (both[x] == both[y]).mean():.2f}%")
print("\n".join(facts))
with open(os.path.join(OUT, "facts.txt"), "w") as f:
    f.write("\n".join(facts) + "\n")
