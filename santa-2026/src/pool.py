"""Collect EVERY distinct program per puzzle from all downloaded CSVs/JSON stores (not just the shortest),
so programs from different public lineages can be recombined value-by-value.

  python src/pool.py                  # writes solutions/pool_scored.json: {id: [program, ...]} (shortest first)
  python src/pool.py --slack 40       # keep programs up to best+40 instructions long (default 30)

Programs are replayed (not fully validated): only their computed VALUES and the recipes between them are
used downstream, and every final program is checked by the exact referee before it is kept.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

from calc import NREG, ROOT, load_best, load_puzzles

csv.field_size_limit(10**9)
POOL = ROOT / "solutions" / "pool_scored.json"


def replay_ok(p, prog):
    """True if prog runs legally (defined sources, values in range) and covers every target."""
    reg = [None] * NREG
    for i, v in enumerate(p.start):
        reg[i] = v
    seen = set(p.start)
    try:
        for op, a, b, d in prog:
            x, y = reg[a], reg[b]
            if x is None or y is None:
                return False
            if op == "+":
                r = x + y
            elif op == "-":
                r = x - y
            elif op == "*":
                r = x * y
            elif op == "/":
                if x % y:
                    return False
                r = x // y
            else:
                return False
            if not (0 < r <= p.limit):
                return False
            reg[d] = r
            seen.add(r)
    except (TypeError, ValueError, IndexError, ZeroDivisionError):
        return False
    return set(p.targets) <= seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slack", type=int, default=30)
    ap.add_argument("--dirs", nargs="*", default=["data/pub", "data/public"])
    a = ap.parse_args()
    puzzles = {p.id: p for p in load_puzzles("scored")}
    best = load_best("scored")
    progs = {pid: {json.dumps(best[pid], separators=(",", ":"))} for pid in best}
    files = []
    for d in a.dirs:
        files += glob.glob(os.path.join(ROOT, d, "**", "*.csv"), recursive=True)
    files += glob.glob(str(ROOT / "solutions" / "*.json"))
    nrows = 0
    for fn in sorted(files):
        if os.path.basename(fn).startswith("pool_"):
            continue
        try:
            if fn.endswith(".json"):
                with open(fn, encoding="utf-8") as f:
                    rows = [(k, json.dumps(v, separators=(",", ":"))) for k, v in json.load(f).items()]
            else:
                with open(fn, newline="", encoding="utf-8", errors="replace") as f:
                    rd = csv.DictReader(f)
                    if not rd.fieldnames or "id" not in rd.fieldnames or "program" not in rd.fieldnames:
                        continue
                    rows = [(r["id"], r["program"]) for r in rd]
        except Exception:
            continue
        for pid, js in rows:
            if pid not in puzzles:
                continue
            try:
                prog = json.loads(js)
            except Exception:
                continue
            if not isinstance(prog, list) or len(prog) > len(best[pid]) + a.slack:
                continue
            key = json.dumps(prog, separators=(",", ":"))
            if key in progs[pid]:
                continue
            if replay_ok(puzzles[pid], prog):
                progs[pid].add(key)
                nrows += 1
    out = {pid: sorted((json.loads(k) for k in ks), key=len) for pid, ks in progs.items()}
    POOL.parent.mkdir(exist_ok=True)
    with open(POOL, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))
    n = [len(v) for v in out.values()]
    print(f"{len(files)} files, {nrows} extra distinct programs; per puzzle: min {min(n)} median {sorted(n)[len(n)//2]} max {max(n)} -> {POOL}")


if __name__ == "__main__":
    main()
