"""Drive the C++ solver in parallel, validate every program, merge improvements into the best store.

  python src/cpprun.py --set practice                       # benchmark
  python src/cpprun.py --set scored --seed 7 --noise 0.5    # new randomized pass, keeps per-puzzle best
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from calc import ROOT, check, load_best, load_puzzles, lower_bound, merge_into_best, score

EXE = ROOT / "cpp" / ("solver.exe")


def run_chunk(chunk, args, tmpdir: Path, k: int):
    fin, fout = tmpdir / f"in{k}.txt", tmpdir / f"out{k}.txt"
    with open(fin, "w") as f:
        f.write(f"{len(chunk)}\n")
        for p in chunk:
            f.write(f"{p.id} {len(p.start)} {' '.join(map(str, p.start))} {len(p.targets)} {' '.join(map(str, p.targets))} {p.limit}\n")
    cmd = [str(EXE), str(fin), str(fout), str(args.seed + k * 1000003), str(args.K), str(args.B0), str(args.maxexact), str(args.noise)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(f"chunk {k} exit {r.returncode}: {r.stderr[-500:]}")
    out = {}
    if fout.exists():
        for line in fout.read_text().splitlines():
            pid, js = line.split(" ", 1)
            out[pid] = json.loads(js)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="practice", choices=["practice", "scored"])
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--K", type=float, default=4.0)
    ap.add_argument("--B0", type=float, default=20.0)
    ap.add_argument("--maxexact", type=int, default=5)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--nomerge", action="store_true")
    a = ap.parse_args()
    puzzles = load_puzzles(a.set)
    if a.ids:
        puzzles = [p for p in puzzles if p.id in set(a.ids)]
    byid = {p.id: p for p in puzzles}
    # interleave so chunks get similar difficulty
    chunks = [puzzles[i::a.workers] for i in range(a.workers)]
    chunks = [c for c in chunks if c]
    t0 = time.time()
    res = {}
    with tempfile.TemporaryDirectory() as td, ThreadPoolExecutor(len(chunks)) as ex:
        for out in ex.map(lambda kc: run_chunk(kc[1], a, Path(td), kc[0]), enumerate(chunks)):
            res.update(out)
    bad = 0
    for pid in list(res):
        err = check(byid[pid], res[pid])
        if err:
            bad += 1
            print(f"  INVALID {pid}: {err}")
            del res[pid]
    tot = score(res)
    lb = sum(lower_bound(byid[k]) for k in res)
    print(f"[{a.set} seed={a.seed} K={a.K} B0={a.B0} maxexact={a.maxexact} noise={a.noise}] solved {len(res)}/{len(puzzles)} invalid={bad} "
          f"total={tot} lb={lb} ratio={tot / max(lb, 1):.3f} time={time.time() - t0:.0f}s")
    fam = defaultdict(lambda: [0, 0, 0])
    for k, v in res.items():
        p = byid[k]
        f = fam[p.family or "?"]
        f[0] += 1; f[1] += len(v); f[2] += lower_bound(p)
    if len(fam) > 1:
        for f, (n, s, l) in sorted(fam.items()):
            print(f"  {f:15s} n={n:4d} instr={s:7d} lb={l:6d} ratio={s / max(l, 1):.2f}")
    if not a.nomerge:
        imp, saved = merge_into_best(res, a.set, puzzles=load_puzzles(a.set))
        print(f"best store: improved {imp}, saved {saved}; best total now {score(load_best(a.set))}")


if __name__ == "__main__":
    main()
