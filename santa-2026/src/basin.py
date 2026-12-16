"""Basin test: build puzzles FROM SCRATCH (our solver), then run our LNS on that fresh program,
and log how the length falls compared with the public frontier.

Question it answers: does constructor + LNS land in a *different* basin that could beat the public
lineage, or does it stall above it?  Any result shorter than the stored best is merged (validated).

  python src/basin.py --ids scored_0848 scored_0006 --minutes 20 --round 60
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from calc import check, load_best, load_puzzles, merge_into_best
from osenv import binary, default_workers

OPI = {"+": 0, "-": 1, "*": 2, "/": 3}


def solve_scratch(p, seed: int, noise: float, td: Path) -> list:
    fin, fout = td / f"s_{p.id}.txt", td / f"so_{p.id}.txt"
    fin.write_text(f"1\n{p.id} {len(p.start)} {' '.join(map(str, p.start))} {len(p.targets)} "
                   f"{' '.join(map(str, p.targets))} {p.limit}\n", encoding="utf-8")
    subprocess.run([str(binary("solver", quiet=True)), str(fin), str(fout), str(seed), "4.0", "20.0", "5", str(noise)],
                   check=True, capture_output=True)
    return json.loads(fout.read_text(encoding="utf-8").split(" ", 1)[1])


def lns_round(p, prog: list, secs: int, seed: int, td: Path) -> list:
    fin, fout = td / f"l_{p.id}.txt", td / f"lo_{p.id}.txt"
    flat = " ".join(f"{OPI[o]} {a} {b} {d}" for o, a, b, d in prog)
    fin.write_text(f"1\n{p.id} {len(p.start)} {' '.join(map(str, p.start))} {len(p.targets)} "
                   f"{' '.join(map(str, p.targets))} {p.limit} {len(prog)} {flat}\n", encoding="utf-8")
    fout.unlink(missing_ok=True)
    subprocess.run([str(binary("lns", quiet=True)), str(fin), str(fout), str(secs), str(seed)], capture_output=True)
    if fout.exists() and fout.read_text(encoding="utf-8").strip():
        new = json.loads(fout.read_text(encoding="utf-8").split(" ", 1)[1])
        if len(new) < len(prog) and check(p, new) is None:
            return new
    return prog


def work(p, frontier: int, a) -> tuple[str, list, list]:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        prog = solve_scratch(p, a.seed, a.noise, td)
        traj = [len(prog)]
        end = time.time() + a.minutes * 60
        k = 0
        while time.time() < end:
            prog = lns_round(p, prog, a.round, a.seed * 1000 + k, td)
            traj.append(len(prog)); k += 1
            print(f"  {p.id} round {k}: {len(prog)}  (frontier {frontier})", flush=True)
        return p.id, prog, traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--round", type=int, default=60, help="seconds per LNS round")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=default_workers())
    a = ap.parse_args()
    binary("solver"); binary("lns")
    best = load_best()
    puzzles = [p for p in load_puzzles() if p.id in set(a.ids)]
    with ThreadPoolExecutor(min(a.workers, len(puzzles))) as ex:
        res = list(ex.map(lambda p: work(p, len(best[p.id]), a), puzzles))
    print("\nid            scratch -> after LNS   frontier   gap")
    wins = {}
    for pid, prog, traj in res:
        fr = len(best[pid])
        print(f"{pid}  {traj[0]:7d} -> {traj[-1]:7d}   {fr:8d}   {traj[-1] - fr:+d}   traj {traj[::max(1, len(traj) // 8)]}")
        if len(prog) < fr:
            wins[pid] = prog
    if wins:
        imp, saved = merge_into_best(wins)
        print(f"merged {imp} puzzles, saved {saved}")


if __name__ == "__main__":
    main()
