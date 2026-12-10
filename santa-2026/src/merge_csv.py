"""Merge any number of program CSVs (columns id + program; several rows per id allowed) into the
best-per-puzzle store. Every program is validated by the exact referee first; files without
id/program columns are skipped.

  python src/merge_csv.py data/public/*/*.csv data/pubds/*/*.csv
"""
from __future__ import annotations

import csv
import json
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


def main(files):
    puzzles = load_puzzles("scored")
    byid = {p.id: p for p in puzzles}
    for fn in files:
        best = load_best("scored")
        sol = read_csv(fn, byid, best)
        if sol is None:
            continue
        imp, saved = merge_into_best(sol, "scored", puzzles)
        if imp:
            print(f"{fn}: improved {imp} puzzles (-{saved})")
    print("best total:", score(load_best("scored")))


if __name__ == "__main__":
    main(sys.argv[1:])
