#!/usr/bin/env python3
"""
run_experiments.py
------------------
Runs the complete experimental campaign with the compiled `knapsack` program.

Protocol (also described in the report, section 5):
  * time limit 10 s per run, memory budget 2 GiB per run;
  * every completed run is repeated and averaged: 5 runs, or 3 runs when the
    first run takes >= 1 s; runs that hit a limit are reported, not repeated;
  * fractional greedy strategies : all 1000 instances of all 15 sizes;
  * dynamic programming          : all 1000 instances of all 15 sizes;
  * exhaustive search            : all 1000 instances for n <= 20,
                                   stratified sample (10 replicates/family) for n >= 30,
                                   with a cut-off rule: an algorithm is run on a family
                                   at size n only if it solved at least one instance of
                                   that family at the previous size; otherwise the
                                   instances are recorded as NOT_RUN.

The campaign is split into independent units that can run on several cores:
  * one unit per exhaustive algorithm (all sizes in order, because of the cut-off rule);
  * one unit per (size, family) for dynamic programming when n >= 250, one unit per size below;
  * one unit per size for the greedy strategies.
Each unit runs one `knapsack bench` process at a time, so a unit always uses one core.

  python run_experiments.py --data DATA --out results/raw --workers 3

With --workers K, K units run at the same time (one per core). The results reported
were produced with 3 workers on a 4-core machine, the fourth core being left to the system.
"""
import argparse
import csv
import glob
import os
import subprocess
import time
from multiprocessing import Pool

SIZES = [10, 20, 30, 50, 75, 100, 150, 250, 400, 650, 1000, 1600, 2500, 4000, 10000]
EXHAUSTIVE = ["dfs_rec", "dfs_iter", "bfs"]
FAMILIES = ["uncorrelated", "weakly_correlated", "strongly_correlated", "inverse_strongly_correlated",
            "almost_equal_weights", "subset_sum", "multiple_optima", "greedy_trap", "small_capacity",
            "large_capacity"]
COMMON = ["--timeout", "10", "--memcap", "2048", "--reps", "5", "--long-reps", "3",
          "--long-run-ms", "1000", "--quiet"]
HEADER = ("instance_id,family,n,replicate,capacity,algorithm,status,value,n_selected,time_ms_mean,"
          "time_ms_min,time_ms_max,time_ms_std,runs,work,peak_container,peak_memory_bytes,valid").split(",")

CFG = {}   # exe, data, out, log: filled in main() and passed to the workers


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(CFG["log"], "a") as f:
        f.write(line + "\n")


def instances(n):
    with open(os.path.join(CFG["data"], f"knapsack_n{n:04d}", f"instances_n{n:04d}.csv")) as f:
        return list(csv.DictReader(f))


def bench(n, algos, out, sol, extra):
    cmd = [CFG["exe"], "bench", "--data", CFG["data"], "--n", str(n), "--algos", algos, "--out", out,
           "--solutions", sol] + COMMON + extra
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        raise SystemExit(f"bench failed (rc={rc}): {' '.join(cmd)}")


def exhaustive_chain(algo):
    out = CFG["out"]
    solved_prev = None     # families solved at the previous size
    for n in SIZES:
        sample = 0 if n <= 20 else 10
        insts = [r for r in instances(n) if sample == 0 or int(r["replicate"]) <= sample]
        families = sorted({r["family"] for r in insts})
        allowed = families if solved_prev is None else sorted(solved_prev)
        res = os.path.join(out, f"exhaustive_n{n:04d}_{algo}.csv")
        sol = os.path.join(out, f"solutions_exhaustive_n{n:04d}_{algo}.csv")
        t0 = time.time()
        if allowed:
            extra = ["--families", ",".join(allowed)]
            if sample:
                extra += ["--replicates", str(sample)]
            bench(n, algo, res, sol, extra)
        else:
            with open(res, "w", newline="") as f:
                csv.writer(f).writerow(HEADER)
            with open(sol, "w") as f:
                f.write("instance_id,algorithm,value,items\n")
        # instances of families that were cut off -> NOT_RUN rows
        with open(res, "a", newline="") as f:
            w = csv.writer(f)
            for r in insts:
                if r["family"] not in allowed:
                    w.writerow([r["instance_id"], r["family"], n, r["replicate"], r["capacity"], algo,
                                "NOT_RUN", "", 0, "", "", "", "", 0, 0, 0, 0, 1])
        with open(res) as f:
            rows = list(csv.DictReader(f))
        solved_prev = {r["family"] for r in rows if r["status"] == "OK"}
        log(f"exhaustive n={n} {algo}: {len(rows)} rows, solved families={sorted(solved_prev)} "
            f"({time.time() - t0:.0f}s)")


def run_unit(unit):
    kind, arg = unit
    t0 = time.time()
    if kind == "exhaustive":
        exhaustive_chain(arg)
        tag = f"exhaustive_{arg}"
    elif kind == "dp":
        n, fam = arg
        tag = f"dp_n{n:04d}_{fam or 'all'}"
        parts = os.path.join(CFG["out"], "parts")
        bench(n, "dp", os.path.join(parts, tag + ".csv"), os.path.join(parts, "solutions_" + tag + ".csv"),
              ["--families", fam] if fam else [])
    else:
        n = arg
        tag = f"greedy_n{n:04d}"
        bench(n, "greedy", os.path.join(CFG["out"], tag + ".csv"),
              os.path.join(CFG["out"], f"solutions_{tag}.csv"), [])
    log(f"{tag} done ({time.time() - t0:.0f}s)")


def merge_dp():
    """dp_nXXXX_<family>.csv parts -> one dp_nXXXX.csv per size, in instance order"""
    parts = os.path.join(CFG["out"], "parts")
    for n in SIZES:
        for prefix in ("dp", "solutions_dp"):
            rows, header = [], None
            for p in sorted(glob.glob(os.path.join(parts, f"{prefix}_n{n:04d}_*.csv"))):
                with open(p, newline="") as f:
                    r = csv.reader(f)
                    header = next(r)
                    rows += list(r)
            if header is None:
                continue
            rows.sort(key=lambda row: row[0])      # stable: keeps dp_td before dp_bu
            with open(os.path.join(CFG["out"], f"{prefix}_n{n:04d}.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(rows)


def init(cfg):
    CFG.update(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/raw")
    ap.add_argument("--workers", type=int, default=1, help="units run at the same time (one core each)")
    ap.add_argument("--exe", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "knapsack"))
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "parts"), exist_ok=True)
    exe = os.path.abspath(a.exe)
    if os.name == "nt" and not exe.endswith(".exe"):
        exe += ".exe"
    cfg = dict(exe=exe, data=a.data, out=a.out, log=os.path.join(a.out, "log_campaign.txt"))
    init(cfg)
    # longest units first, so that the workers finish at about the same time
    units = [("exhaustive", algo) for algo in EXHAUSTIVE]
    for n in sorted(SIZES, reverse=True):
        units += [("dp", (n, fam)) for fam in FAMILIES] if n >= 250 else [("dp", (n, ""))]
    units += [("greedy", n) for n in SIZES]
    log(f"start: {len(units)} units, {a.workers} worker(s)")
    if a.workers <= 1:
        for u in units:
            run_unit(u)
    else:
        with Pool(a.workers, initializer=init, initargs=(cfg,)) as pool:
            for _ in pool.imap_unordered(run_unit, units):
                pass
    merge_dp()
    log("finished")


if __name__ == "__main__":
    main()
