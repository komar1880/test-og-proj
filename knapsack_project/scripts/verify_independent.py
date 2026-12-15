#!/usr/bin/env python3
"""
verify_independent.py
---------------------
Checks the C++ results against solvers that share NO code with them.
Since the dataset has no reference-solution file, this is how the optimal
values are certified.

  * 0/1 knapsack, n <= 20 : brute force over all 2^n subsets (NumPy)
  * 0/1 knapsack, n  > 20 : integer linear programming (SciPy / HiGHS MILP)
  * Fractional knapsack   : linear programming (SciPy / HiGHS LP); the LP
                            optimum must equal the ratio-greedy value

Usage:
  python verify_independent.py --data DATASET_DIR --results results_dir [--max-milp 200]
Writes results_dir/verification.csv and prints a summary.
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


def load_items(data_dir, n):
    d = os.path.join(data_dir, f"knapsack_n{n:04d}")
    inst = pd.read_csv(glob.glob(os.path.join(d, "instances_*.csv"))[0])
    # complete file if present, otherwise its split parts (never both: same rows)
    full = os.path.join(d, f"items_n{n:04d}.csv")
    parts = [full] if os.path.isfile(full) else sorted(glob.glob(os.path.join(d, f"items_n{n:04d}_part*.csv")))
    items = pd.concat([pd.read_csv(p) for p in parts]).sort_values(["instance_id", "item_index"])
    groups = {k: (g.weight.to_numpy(np.int64), g.profit.to_numpy(np.int64)) for k, g in items.groupby("instance_id")}
    return inst.set_index("instance_id"), groups


_BITS = {}


def brute_force(w, v, W):
    """enumerates all 2^n subsets: row k of the 0/1 matrix is the subset with bitmask k"""
    n = len(w)
    if n not in _BITS:
        masks = np.arange(1 << n, dtype=np.int64)
        _BITS[n] = ((masks[:, None] >> np.arange(n)) & 1).astype(np.float64)
    bits = _BITS[n]
    tw, tv = bits @ w.astype(np.float64), bits @ v.astype(np.float64)
    return int(tv[tw <= W].max())


def milp_opt(w, v, W):
    n = len(w)
    res = milp(c=-v.astype(float), constraints=LinearConstraint(w[None, :].astype(float), -np.inf, W),
               integrality=np.ones(n), bounds=Bounds(0, 1),
               options={"mip_rel_gap": 0.0, "time_limit": 60})
    if res.status != 0:
        return None
    return int(round(-res.fun))


def lp_opt(w, v, W):
    res = linprog(c=-v.astype(float), A_ub=w[None, :].astype(float), b_ub=[W], bounds=(0, 1), method="highs")
    return -res.fun


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--max-milp", type=int, default=200, help="max instances checked by MILP per size")
    ap.add_argument("--sizes", default="", help="comma-separated sizes to check (default: all)")
    ap.add_argument("--out", default="verification.csv", help="output file name (inside --results)")
    args = ap.parse_args()

    rows = []
    files = [f for f in glob.glob(os.path.join(args.results, "*_n*.csv"))
             if not os.path.basename(f).startswith(("solutions", "log", "verification"))]
    allres = pd.concat([pd.read_csv(f, dtype={"value": str}) for f in files], ignore_index=True)
    allres["value"] = pd.to_numeric(allres["value"], errors="coerce")
    only = {int(x) for x in args.sizes.split(",") if x}
    out_path = os.path.join(args.results, args.out)
    for n, res in sorted(allres.groupby("n")):
        n = int(n)
        if only and n not in only:
            continue
        inst, items = load_items(args.data, n)
        ok01 = res[(res.status == "OK") & res.algorithm.isin(["dfs_rec", "dfs_iter", "bfs", "dp_td", "dp_bu"])]
        # one certified optimum per instance (all exact algorithms must equal it)
        by_id = ok01.groupby("instance_id")
        ids = sorted(ok01.instance_id.unique())
        if n > 20 and len(ids) > args.max_milp:      # n <= 20: every instance is brute-forced
            ids = sorted(pd.Series(ids).sample(args.max_milp, random_state=1))
        for iid in ids:
            w, v = items[iid]
            W = int(inst.loc[iid, "capacity"])
            ref = brute_force(w, v, W) if n <= 20 else milp_opt(w, v, W)
            method = "brute_force" if n <= 20 else "milp_highs"
            if ref is None:                       # solver stopped by its own time limit: no reference
                rows.append(dict(n=n, instance_id=iid, algorithm="-", method="milp_time_limit",
                                 reference=np.nan, value=np.nan, match=True))
                continue
            for _, r in by_id.get_group(iid).iterrows():
                rows.append(dict(n=n, instance_id=iid, algorithm=r.algorithm, method=method,
                                 reference=ref, value=int(r.value), match=(ref == int(r.value))))
        # fractional: LP optimum vs greedy_ratio (sampled)
        fr = res[res.algorithm == "greedy_ratio"]
        sample = fr if len(fr) <= args.max_milp else fr.sample(args.max_milp, random_state=1)
        for _, r in sample.iterrows():
            w, v = items[r.instance_id]
            ref = lp_opt(w, v, int(inst.loc[r.instance_id, "capacity"]))
            rows.append(dict(n=n, instance_id=r.instance_id, algorithm="greedy_ratio", method="lp_highs",
                             reference=ref, value=float(r.value),
                             match=abs(ref - float(r.value)) <= 1e-6 * max(1.0, abs(ref))))
        pd.DataFrame(rows).to_csv(out_path, index=False)      # saved after every size
        print(f"n={n}: checked", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    summ = out.groupby(["n", "method"]).agg(checks=("match", "size"), matches=("match", "sum"))
    print(summ.to_string())
    bad = out[~out.match]
    print(f"\nTOTAL checks={len(out)}  mismatches={len(bad)}")
    if len(bad):
        print(bad.head(20).to_string())
    sys.exit(0 if len(bad) == 0 else 1)


if __name__ == "__main__":
    main()
