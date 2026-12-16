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
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from calc import check, load_best, load_puzzles, lower_bound, merge_into_best, score
from osenv import binary, default_workers


def run_chunk(chunk, args, tmpdir: Path, k: int):
    fin, fout = tmpdir / f"in{k}.txt", tmpdir / f"out{k}.txt"
    with open(fin, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{len(chunk)}\n")
        for p in chunk:
            f.write(f"{p.id} {len(p.start)} {' '.join(map(str, p.start))} {len(p.targets)} {' '.join(map(str, p.targets))} {p.limit}\n")
    cmd = [str(binary("solver", quiet=True)), str(fin), str(fout), str(args.seed + k * 1000003), str(args.K), str(args.B0), str(args.maxexact), str(args.noise)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(f"chunk {k} exit {r.returncode}: {r.stderr[-500:]}")
    out = {}
    if fout.exists():
        for line in fout.read_text(encoding="utf-8").splitlines():
            pid, js = line.split(" ", 1)
            out[pid] = json.loads(js)
    return out


def progress(tmpdir: Path, nchunks: int, total: int, t0: float):
    """The solver flushes one line per finished puzzle, so counting lines = puzzles done."""
    done = 0
    for k in range(nchunks):
        try:
            done += (tmpdir / f"out{k}.txt").read_bytes().count(b"\n")
        except OSError:
            pass
    el = time.time() - t0
    eta = f"~{el / done * (total - done) / 60:.0f} min left" if done else "estimating..."
    bar = "#" * (30 * done // max(total, 1))
    print(f"\r  [{bar:<30}] {done}/{total}  {el / 60:.1f} min elapsed, {eta}   ", end="", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="practice", choices=["practice", "scored"])
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--K", type=float, default=4.0)
    ap.add_argument("--B0", type=float, default=20.0)
    ap.add_argument("--maxexact", type=int, default=5)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--nomerge", action="store_true")
    a = ap.parse_args()
    binary("solver")  # build once up front (no-op if current) so workers don't race to compile
    puzzles = load_puzzles(a.set)
    if a.ids:
        puzzles = [p for p in puzzles if p.id in set(a.ids)]
    byid = {p.id: p for p in puzzles}
    # interleave so chunks get similar difficulty
    chunks = [puzzles[i::a.workers] for i in range(a.workers)]
    chunks = [c for c in chunks if c]
    t0 = time.time()
    res = {}
    if a.noise == 0 and a.seed != 1:
        print(f"note: --seed only matters with --noise > 0; with noise=0 this run is identical to seed 1")
    print(f"solving {len(puzzles)} {a.set} puzzles on {len(chunks)} workers...", flush=True)
    with tempfile.TemporaryDirectory() as td, ThreadPoolExecutor(len(chunks)) as ex:
        futs = [ex.submit(run_chunk, c, a, Path(td), k) for k, c in enumerate(chunks)]
        while not all(f.done() for f in futs):
            wait(futs, timeout=5)
            progress(Path(td), len(chunks), len(puzzles), t0)
        print()
        for f in futs:
            res.update(f.result())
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
