"""Run the C++ cut-&-regrow LNS over programs in the best store, in parallel; merge any improvements.

  python src/lnsrun.py --secs 10 --seed 1                 # sweep all 1,000 puzzles, 10 s each
  python src/lnsrun.py --secs 60 --ids scored_0001 ...    # focus on a few
  python src/lnsrun.py --secs 20 --loop                   # keep sweeping forever with new seeds (Ctrl-C to stop)
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from calc import load_best, load_puzzles, merge_into_best, score
from osenv import binary, default_workers
OPI = {"+": 0, "-": 1, "*": 2, "/": 3}


def run_chunk(chunk, best, secs, seed, td: Path, k: int):
    fin, fout = td / f"lin{k}.txt", td / f"lout{k}.txt"
    with open(fin, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{len(chunk)}\n")
        for p in chunk:
            prog = best[p.id]
            flat = " ".join(f"{OPI[o]} {a} {b} {d}" for o, a, b, d in prog)
            f.write(f"{p.id} {len(p.start)} {' '.join(map(str, p.start))} {len(p.targets)} "
                    f"{' '.join(map(str, p.targets))} {p.limit} {len(prog)} {flat}\n")
    r = subprocess.run([str(binary("lns", quiet=True)), str(fin), str(fout), str(secs), str(seed)], capture_output=True, text=True)
    if r.returncode:
        print(f"chunk {k} exit {r.returncode}: {r.stderr[-300:]}")
    msgs = [l for l in r.stderr.splitlines() if "->" in l]
    out = {}
    if fout.exists():
        for line in fout.read_text(encoding="utf-8").splitlines():
            pid, js = line.split(" ", 1)
            out[pid] = json.loads(js)
    return out, msgs


def sweep(a, seed):
    puzzles = load_puzzles("scored")
    best = load_best("scored")
    if a.ids:
        puzzles = [p for p in puzzles if p.id in set(a.ids)]
    random.Random(seed).shuffle(puzzles)
    chunks = [c for c in (puzzles[i::a.workers] for i in range(a.workers)) if c]
    t0 = time.time()
    res = {}
    with tempfile.TemporaryDirectory() as td, ThreadPoolExecutor(len(chunks)) as ex:
        futs = [ex.submit(run_chunk, c, best, a.secs, seed * 100 + k, Path(td), k) for k, c in enumerate(chunks)]
        for f in futs:
            out, msgs = f.result()
            res.update(out)
            for m in msgs:
                print("  ", m)
    imp, saved = merge_into_best(res, "scored")
    print(f"[seed {seed}] {len(puzzles)} puzzles x {a.secs}s in {time.time() - t0:.0f}s: improved {imp}, saved {saved}; "
          f"best total {score(load_best('scored'))}", flush=True)
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--loop", action="store_true")
    a = ap.parse_args()
    binary("lns")  # build once up front (no-op if current)
    seed = a.seed
    while True:
        sweep(a, seed)
        if not a.loop:
            break
        seed += 1


if __name__ == "__main__":
    main()
