# Knapsack Problem: Implementation and Experimental Performance Analysis

USTHB, Computer Science Faculty, SOFT.ENG-ING3, Advanced Algorithms and Complexity, 2026/2027.
Group: Maria, Rania, Alaa, Ikram.

## Contents

```
src/                      C++17 implementation (no external library)
  knapsack.hpp            common types (Instance, results, limits)
  instance_io.cpp         CSV loader (items_nXXXX.csv, or its parts items_nXXXX_partYY.csv)
  exhaustive.cpp          recursive DFS, iterative DFS, iterative BFS
  dynamic_programming.cpp top-down (memoization), bottom-up (tabulation)
  greedy.cpp              fractional knapsack: 3 greedy strategies
  validate.cpp            independent check of every returned solution
  main.cpp                command-line program (solve / bench)
scripts/
  split_large_csv.py      splits the item files larger than 30 MB (instance boundaries kept)
  run_experiments.py      full experimental campaign (protocol of the report)
  verify_independent.py   certifies optimal values with brute force / SciPy HiGHS (MILP, LP)
  analyze.py, figures.py  summary tables (.csv, .md) and figures of the report
  report_tables.py        LaTeX tables of the report (report/tables/)
results/
  raw/                    one CSV per algorithm family and size, and the selected items of every
                          run (solutions_*.csv; the greedy ones, with fractions, take about 130 MB)
  all_results.csv         every run, merged
  verification*.csv       independent certification (brute force, HiGHS MILP / LP): 0 mismatches
  idle_check/             a few groups re-run one at a time on the idle machine (report, section 5.2)
  tables/                 summary tables (.csv and .md)
  figures/                figures used in the report (.png)
```

## Build

Linux / macOS:
```
g++ -std=c++17 -O2 -o knapsack src/*.cpp
```
Windows (MinGW-w64 / MSYS2), with a larger stack for the recursive algorithms (n = 10 000):
```
g++ -std=c++17 -O2 -Wl,--stack,268435456 -o knapsack.exe src/*.cpp
```

## Dataset layout

```
knapsack_dataset_students/
  knapsack_n0010/instances_n0010.csv  items_n0010.csv
  ...
  knapsack_n4000/instances_n4000.csv  items_n4000.csv  (or items_n4000_part01.csv ... part04.csv)
  knapsack_n10000/instances_n10000.csv items_n10000.csv (or items_n10000_part01.csv ... part09.csv)
```
The loader reads the complete file `items_nXXXX.csv` when it is present and the split parts
otherwise. The folder may contain both: the rows are the same and are read only once.

## Demonstration (defense)

Solve one instance with every algorithm and print the selected items:
```
./knapsack solve --data knapsack_dataset_students --n 10 --id KB000001
./knapsack solve --data knapsack_dataset_students --n 20 --id KB001701 --algos exhaustive,dp
./knapsack solve --data knapsack_dataset_students --n 1000 --id KB010701 --algos dp,greedy
```
For the fractional strategies the output shows `item:fraction` for the item taken partially.

## Reproduce the experiments

```
./knapsack bench --data DATA --n 20 --algos all --out results_n0020.csv --solutions sol_n0020.csv
python scripts/run_experiments.py --data DATA --out results/raw --workers 3
python scripts/verify_independent.py --data DATA --results results/raw
python scripts/analyze.py --raw results/raw --out results
python scripts/report_tables.py results results/raw ../report/tables
```
Python packages: numpy, pandas, matplotlib, scipy, tabulate.

Protocol: greedy strategies and dynamic programming on all 15 000 instances; exhaustive search
on all instances for n <= 20 and on replicates 1-10 of every family for n >= 30 (with the
cut-off rule described in the report). `run_experiments.py` splits the campaign into units
(one per exhaustive algorithm, one per size and family for dynamic programming, one per size
for the greedy strategies) and runs `--workers` units at a time, one per core. All the results
in `results/` come from one campaign on one machine (4 cores, 3 workers).

Algorithm names: `dfs_rec dfs_iter bfs dp_td dp_bu greedy_value greedy_weight greedy_ratio`;
groups: `exhaustive dp greedy all`.
Instance filters for `bench`: `--families f1,f2`, `--replicates K` (replicates 1..K),
`--min-replicate K` (replicates K..100).
Limits: `--timeout 10` (seconds) and `--memcap 2048` (MiB) by default. A run that exceeds a limit is
reported as `TIMEOUT` or `MEMORY_LIMIT`, never estimated.
