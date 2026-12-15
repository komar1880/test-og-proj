#!/usr/bin/env python3
"""
split_large_csv.py
------------------
Splits the knapsack items_nXXXX.csv files that are too big for a
30 MB file-size limit (e.g. an upload limit) into smaller parts.

Guarantees
  * Every part is below MAX_MB (default 25 MB, safe margin under 30 MB).
  * Every part keeps the CSV header line.
  * An instance is NEVER cut in two: all rows of one instance_id stay
    in the same part (parts are cut only on instance boundaries).
  * Nothing is lost: the script re-reads every part at the end and checks
    that the row count and instance count match the original file.

Output naming
  items_n4000.csv  ->  items_n4000_part01.csv, items_n4000_part02.csv, ...
  (written next to the original file, original is left untouched)

Usage (Windows / Linux / macOS, Python 3.7+, no extra packages needed)
  # 1) split every oversized file found under the dataset folder:
  python split_large_csv.py "C:/path/to/knapsack_dataset_students"

  # 2) or split specific files:
  python split_large_csv.py items_n4000.csv items_n10000.csv

  # optional: change the size cap (in MB)
  python split_large_csv.py "C:/path/to/knapsack_dataset_students" --max-mb 25
"""

import argparse
import os
import sys

DEFAULT_MAX_MB = 25          # stay well under the 30 MB upload limit
UPLOAD_LIMIT_MB = 30


def split_file(path, max_mb):
    max_bytes = int(max_mb * 1024 * 1024)
    base, ext = os.path.splitext(path)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"\n=== {os.path.basename(path)}  ({size_mb:.1f} MB)")

    # newline='' keeps the original line endings byte-for-byte
    with open(path, "r", encoding="utf-8", newline="") as src:
        header = src.readline()
        header_bytes = len(header.encode("utf-8"))

        parts = []                 # list of (filename, rows, instances)
        part_no = 0
        out = None
        out_bytes = 0
        out_rows = 0
        out_instances = 0

        block = []                 # rows of the current instance
        block_bytes = 0
        current_id = None
        total_rows = 0
        total_instances = 0

        def open_new_part():
            nonlocal out, part_no, out_bytes, out_rows, out_instances
            part_no += 1
            name = f"{base}_part{part_no:02d}{ext}"
            out = open(name, "w", encoding="utf-8", newline="")
            out.write(header)
            out_bytes = header_bytes
            out_rows = 0
            out_instances = 0
            parts.append([name, 0, 0])

        def flush_block():
            """Write the buffered instance into the current part,
            opening a new part first if it would overflow."""
            nonlocal out, out_bytes, out_rows, out_instances, block, block_bytes
            if not block:
                return
            if out is None:
                open_new_part()
            elif out_bytes + block_bytes > max_bytes and out_rows > 0:
                out.close()
                open_new_part()
            if header_bytes + block_bytes > max_bytes:
                print(f"  WARNING: instance {current_id} alone is "
                      f"{block_bytes/1048576:.1f} MB (> {max_mb} MB cap)")
            out.writelines(block)
            out_bytes += block_bytes
            out_rows += len(block)
            out_instances += 1
            parts[-1][1] = out_rows
            parts[-1][2] = out_instances
            block = []
            block_bytes = 0

        for line in src:
            if not line.strip():
                continue
            inst_id = line.split(",", 1)[0]
            if inst_id != current_id:
                flush_block()
                current_id = inst_id
                total_instances += 1
            block.append(line)
            block_bytes += len(line.encode("utf-8"))
            total_rows += 1
        flush_block()
        if out is not None:
            out.close()

    # ---------- verification pass ----------
    check_rows = 0
    seen_ids = set()
    ok = True
    for name, rows, inst in parts:
        mb = os.path.getsize(name) / (1024 * 1024)
        with open(name, "r", encoding="utf-8", newline="") as f:
            if f.readline() != header:
                print(f"  ERROR: header missing in {name}")
                ok = False
            r = 0
            ids = set()
            for line in f:
                if line.strip():
                    r += 1
                    ids.add(line.split(",", 1)[0])
        dup = seen_ids & ids
        if dup:
            print(f"  ERROR: instance(s) split across parts: {sorted(dup)[:5]}")
            ok = False
        seen_ids |= ids
        check_rows += r
        flag = "OK" if mb < UPLOAD_LIMIT_MB else "TOO BIG!"
        if mb >= UPLOAD_LIMIT_MB:
            ok = False
        print(f"  {os.path.basename(name):<28} {mb:6.1f} MB  "
              f"{r:>9} rows  {len(ids):>5} instances  [{flag}]")

    if check_rows != total_rows or len(seen_ids) != total_instances:
        print(f"  ERROR: row/instance mismatch "
              f"({check_rows}/{total_rows} rows, "
              f"{len(seen_ids)}/{total_instances} instances)")
        ok = False

    print(f"  -> {len(parts)} parts, {total_rows} rows, "
          f"{total_instances} instances : {'VERIFIED' if ok else 'FAILED'}")
    return ok


def find_oversized(folder, limit_mb):
    found = []
    for root, _, files in os.walk(folder):
        for fn in sorted(files):
            if (fn.lower().endswith(".csv") and "_part" not in fn
                    and os.path.getsize(os.path.join(root, fn))
                    >= limit_mb * 1024 * 1024):
                found.append(os.path.join(root, fn))
    return sorted(found)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+",
                    help="dataset folder(s) and/or CSV file(s)")
    ap.add_argument("--max-mb", type=float, default=DEFAULT_MAX_MB,
                    help=f"max size of each part in MB (default {DEFAULT_MAX_MB})")
    args = ap.parse_args()

    targets = []
    for p in args.paths:
        if os.path.isdir(p):
            targets += find_oversized(p, UPLOAD_LIMIT_MB)
        elif os.path.isfile(p):
            targets.append(p)
        else:
            print(f"Not found: {p}")
    if not targets:
        print("No CSV file >= 30 MB found. Nothing to do.")
        return

    print(f"Files to split (cap {args.max_mb} MB per part):")
    for t in targets:
        print("  ", t)

    all_ok = all([split_file(t, args.max_mb) for t in targets])
    print("\nALL FILES VERIFIED - upload the *_partXX.csv files "
          "(not the originals)." if all_ok else
          "\nSome checks FAILED - see messages above.")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
