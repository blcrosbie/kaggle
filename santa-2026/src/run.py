"""Run a solver over puzzles in parallel, validate, and merge into the best-per-puzzle store.

  python src/run.py --set practice            # benchmark vs lower bound on practice puzzles
  python src/run.py --set scored              # solve the scored puzzles, merge into solutions/best_scored.json
  python src/run.py --set scored --ids scored_0001 scored_0002 --K 5
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict
from multiprocessing import Pool

from calc import check, load_best, load_puzzles, lower_bound, merge_into_best, score
import greedy
from osenv import default_workers


def _work(args):
    p, K = args
    t0 = time.time()
    try:
        prog = greedy.solve(p, K)
        err = check(p, prog)
    except Exception as e:  # keep the batch alive
        prog, err = None, repr(e)
    return p.id, prog, err, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="practice", choices=["practice", "scored"])
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--K", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=default_workers())
    a = ap.parse_args()
    puzzles = load_puzzles(a.set)
    if a.ids:
        puzzles = [p for p in puzzles if p.id in set(a.ids)]
    byid = {p.id: p for p in puzzles}
    t0 = time.time()
    res = {}
    with Pool(a.workers) as pool:
        for i, (pid, prog, err, dt) in enumerate(pool.imap_unordered(_work, [(p, a.K) for p in puzzles], chunksize=1)):
            if err:
                print(f"  {pid}: FAILED {err}")
            else:
                res[pid] = prog
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(puzzles)}  {time.time() - t0:.0f}s", flush=True)
    tot = score(res)
    lb = sum(lower_bound(byid[k]) for k in res)
    print(f"solved {len(res)}/{len(puzzles)}  total={tot}  lower_bound={lb}  ratio={tot / max(lb, 1):.3f}  {time.time() - t0:.0f}s")
    fam = defaultdict(lambda: [0, 0, 0])
    for k, v in res.items():
        p = byid[k]
        f = fam[p.family or "?"]
        f[0] += 1; f[1] += len(v); f[2] += lower_bound(p)
    for f, (n, s, l) in sorted(fam.items()):
        print(f"  {f:15s} n={n:4d}  instr={s:7d}  lb={l:6d}  per-puzzle={s / n:6.1f}")
    imp, saved = merge_into_best(res, a.set, puzzles=load_puzzles(a.set))
    print(f"best store: improved {imp} puzzles, saved {saved}; best total now {score(load_best(a.set))}")


if __name__ == "__main__":
    main()
