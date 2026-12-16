# -*- coding: utf-8 -*-
"""Terminal animation of an Elf Calculator program: the 48 registers are the "cabin", each instruction
boards one value into a seat, and targets light up when they are produced.

  python src/animate.py scored_0848                  # watch the stored best (frontier) program run
  python src/animate.py scored_0848 --race           # race: frontier vs our from-scratch build (+LNS)
  python src/animate.py scored_0006 --delay 0.15     # slower
  python src/animate.py scored_0848 --race --lns 60  # give our build 60 s of LNS before the race

Ctrl-C stops. Works in Linux terminals and Windows Terminal (ANSI); --nocolor for plain output.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calc import NREG, load_best, load_puzzles  # noqa: E402

COLOR = True
HOME = "\033[H"


def paint(text: str) -> str:
    """Overwrite the previous frame in place (no full-screen clear, so no flashing)."""
    return HOME + "\n".join(line + "\033[K" for line in text.split("\n")) + "\033[J"


def c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if COLOR else s


def apply(op, x, y):
    return x + y if op == "+" else x - y if op == "-" else x * y if op == "*" else x // y


class Run:
    """Replays a program one instruction at a time and remembers what just happened."""

    def __init__(self, p, prog, name):
        self.p, self.prog, self.name = p, prog, name
        self.reg = [None] * NREG
        for i, v in enumerate(p.start):
            self.reg[i] = v
        self.targets = set(p.targets)
        self.hit = set(p.start) & self.targets
        self.k = 0
        self.last = None  # (op, a, b, d, x, y, r, is_new_target)

    @property
    def done(self):
        return self.k >= len(self.prog)

    def step(self):
        if self.done:
            self.last = None
            return
        op, a, b, d = self.prog[self.k]
        x, y = self.reg[a], self.reg[b]
        r = apply(op, x, y)
        new = r in self.targets and r not in self.hit
        self.hit.add(r) if r in self.targets else None
        self.reg[d] = r
        self.last = (op, a, b, d, x, y, r, new)
        self.k += 1

    def cell(self, i, wide):
        v = self.reg[i]
        lab = f"r{i:<2d}"
        if v is None:
            body = "·".rjust(19 if wide else 3)
        else:
            body = (str(v).rjust(19) if wide else f"{v.bit_length():2d}b")
        s = f"{lab} {body}" if wide else f"{body}"
        if self.last and i == self.last[3]:
            return c("30;43" if not self.last[7] else "30;42", s)   # seat just filled (green = new target)
        if self.last and i in (self.last[1], self.last[2]):
            return c("36", s)                                       # operands read this step
        if v is not None and v in self.targets:
            return c("32", s)                                       # holds a target
        return c("2", s) if v is None else s

    def grid(self, wide):
        cols = 4 if wide else 6
        rows = []
        for r0 in range(0, NREG, cols):
            sep = " │ " if wide else " "
            rows.append(sep.join(self.cell(i, wide) for i in range(r0, min(r0 + cols, NREG))))
        return rows

    def status(self):
        live = sum(v is not None for v in self.reg)
        bar = "".join(c("32", "■") if t in self.hit else c("2", "□") for t in sorted(set(self.p.targets)))
        lines = [f"{c('1', self.name)}  instruction {self.k}/{len(self.prog)}   targets {len(self.hit & self.targets)}/{len(self.targets)}"
                 f"   seats filled {live}/{NREG}", bar]
        if self.last:
            op, a, b, d, x, y, r, new = self.last
            msg = f"r{d} = r{a} {op} r{b}   {x} {op} {y} = {r}  ({r.bit_length()} bits)"
            lines.append(c("1;32", msg + "   <== TARGET") if new else msg)
        else:
            lines.append(c("1;32", "DONE") if self.hit >= self.targets else "")
        return lines


def frame_single(run, header):
    out = [header, ""] + run.status() + [""] + run.grid(wide=True)
    out += ["", c("2", "legend: ") + c("30;43", " just written ") + " " + c("30;42", " new target ") + " "
            + c("36", "operands") + " " + c("32", "holds a target")]
    return "\n".join(out)


def frame_race(runs, header):
    out = [header, ""]
    for run in runs:
        out += run.status()
        out += run.grid(wide=False)
        out.append("")
    return "\n".join(out)


def scratch_program(p, lns_secs: int):
    from basin import lns_round, solve_scratch  # builds binaries on first use
    with tempfile.TemporaryDirectory() as td:
        prog = solve_scratch(p, 1, 0.0, Path(td))
        if lns_secs:
            prog = lns_round(p, prog, lns_secs, 1, Path(td))
    return prog


def main():
    global COLOR
    ap = argparse.ArgumentParser()
    ap.add_argument("id", nargs="?", default="scored_0848")
    ap.add_argument("--race", action="store_true", help="frontier vs our from-scratch build, side by side in time")
    ap.add_argument("--lns", type=int, default=0, help="seconds of LNS on our build before racing")
    ap.add_argument("--delay", type=float, default=0.06)
    ap.add_argument("--hold", type=float, default=8, help="seconds to keep the last frame")
    ap.add_argument("--nocolor", action="store_true")
    a = ap.parse_args()
    COLOR = not a.nocolor and sys.stdout.isatty()
    if os.name == "nt":
        os.system("")  # enables ANSI escape handling in the Windows console

    p = next(q for q in load_puzzles() if q.id == a.id)
    best = load_best()[a.id]
    head = (f"Elf Calculator  {p.id}   start {p.start}   {len(set(p.targets))} targets up to "
            f"{max(p.targets).bit_length()} bits   limit {p.limit.bit_length()} bits")

    if a.race:
        print(f"building our from-scratch program for {p.id}" + (f" + {a.lns}s LNS" if a.lns else "") + " ...", flush=True)
        runs = [Run(p, best, "FRONTIER (stored best)"), Run(p, scratch_program(p, a.lns), "OURS (from scratch)")]
        render = lambda: frame_race(runs, head)  # noqa: E731
        need = 2 * (NREG // 6 + 5) + 2
    else:
        runs = [Run(p, best, "stored best program")]
        render = lambda: frame_single(runs[0], head)  # noqa: E731
        need = NREG // 4 + 10
    if shutil.get_terminal_size().lines < need:
        print(f"(terminal has {shutil.get_terminal_size().lines} lines; {need} fit best)")
        time.sleep(1.5)

    sys.stdout.write("\033[2J\033[?25l")  # clear once, hide cursor
    try:
        while not all(r.done for r in runs):
            for r in runs:
                r.step()
            sys.stdout.write(paint(render()))
            sys.stdout.flush()
            last = runs[0].last
            time.sleep(a.delay * (6 if last and last[7] else 1))  # linger on target hits, like the seat moment
        for r in runs:
            r.last = None
        sys.stdout.write(paint(render()) + "\n")
        if a.race:
            f, o = (len(r.prog) for r in runs)
            print(c("1", f"\nfrontier {f} instructions vs ours {o}  ({o - f:+d}, {100 * (o - f) / f:+.0f}%)"))
        time.sleep(a.hold)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h\n")  # show cursor


if __name__ == "__main__":
    main()
