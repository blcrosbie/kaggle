"""Merge any number of program CSVs (columns id + program; several rows per id allowed) into the
best-per-puzzle store. Every program is validated by the exact referee first; files without
id/program columns are skipped.

  python src/merge_csv.py data/public/*/*.csv data/pubds/*/*.csv
  python src/merge_csv.py best_scored_desktop2.json      # another machine's solutions/best_scored.json
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

from calc import check, load_best, load_puzzles, merge_into_best, score

csv.field_size_limit(10**9)


def read_csv(fn, byid, best):
    """Shortest valid program per id in this file, only where it could beat the current best."""
    out = {}
    with open(fn, newline="", encoding="utf-8", errors="replace") as f:
        rd = csv.DictReader(f)
        if not rd.fieldnames or "id" not in rd.fieldnames or "program" not in rd.fieldnames:
            return None
        for r in rd:
            pid = r["id"]
            if pid not in byid:
                continue
            try:
                prog = json.loads(r["program"])
            except Exception:
                continue
            cur = out.get(pid) or best.get(pid)
            if cur is not None and len(prog) >= len(cur):
                continue
            if check(byid[pid], prog) is None:
                out[pid] = prog
    return out


def expand(args):
    """Expand globs and directories ourselves: PowerShell (Windows) passes `data/public/*/*.csv` through literally."""
    files = []
    for a in args:
        if os.path.isdir(a):
            files += glob.glob(os.path.join(a, "**", "*.csv"), recursive=True)
        elif glob.has_magic(a):
            files += glob.glob(a, recursive=True)
        else:
            files.append(a)
    return sorted(dict.fromkeys(files))


def main(args):
    files = expand(args)
    if not files:
        print("no CSV files matched", args)
    puzzles = load_puzzles("scored")
    byid = {p.id: p for p in puzzles}
    for fn in files:
        best = load_best("scored")
        if fn.endswith(".json"):  # another machine's best store: {id: program}
            with open(fn, encoding="utf-8") as f:
                sol = {k: v for k, v in json.load(f).items() if k in byid and (k not in best or len(v) < len(best[k]))}
        else:
            sol = read_csv(fn, byid, best)
        if sol is None:
            continue
        imp, saved = merge_into_best(sol, "scored", puzzles)
        if imp:
            print(f"{fn}: improved {imp} puzzles (-{saved})")
    print("best total:", score(load_best("scored")))


if __name__ == "__main__":
    main(sys.argv[1:])
