"""Elf Calculator core: load puzzles, replay/validate programs, keep the best program per puzzle.

Rules (inferred from the overview + data, verify against the Data page if Kaggle ever rejects):
  * 48 registers. Starting values occupy registers 0..k-1; the rest start undefined.
  * Instruction [op, a, b, dst]: op in + - * /, a and b must be defined; both read before dst is written.
  * Every register value must stay a positive integer <= value_limit. '/' must divide exactly; '-' must stay > 0.
  * A target counts as produced if it is a starting value or the result of any instruction.
  * Score = total instructions over all puzzles (lower is better).
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NREG = 48
MAX_INSTR = 4096
MAX_BYTES = 131072
OPS = ("+", "-", "*", "/")


@dataclass
class Puzzle:
    id: str
    start: list[int]
    targets: list[int]
    limit: int
    family: str = ""
    tier: str = ""
    lower_bound: int = 0


def load_puzzles(which: str = "scored") -> list[Puzzle]:
    fn = ROOT / ("puzzles.csv" if which == "scored" else "practice_puzzles.csv")
    out = []
    with open(fn, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append(Puzzle(
                id=r["id"],
                start=json.loads(r["starting_values"]),
                targets=json.loads(r["targets"]),
                limit=int(r["value_limit"]),
                family=r.get("family", ""),
                tier=r.get("design_tier", ""),
                lower_bound=int(r["lower_bound"]) if r.get("lower_bound") else 0,
            ))
    return out


def lower_bound(p: Puzzle) -> int:
    return len(set(p.targets) - set(p.start))


def check(p: Puzzle, prog: list) -> str | None:
    """Return None if prog is a legal, complete program for p, else an error string."""
    if len(prog) > MAX_INSTR:
        return f"too many instructions {len(prog)}"
    if len(json.dumps(prog, separators=(",", ":")).encode()) > MAX_BYTES:
        return "program too many bytes"
    reg: list[int | None] = [None] * NREG
    for i, v in enumerate(p.start):
        reg[i] = v
    need = set(p.targets) - set(p.start)
    for k, ins in enumerate(prog):
        if not (isinstance(ins, list) and len(ins) == 4):
            return f"#{k} malformed {ins}"
        op, a, b, d = ins
        if op not in OPS:
            return f"#{k} bad op {op}"
        for x in (a, b, d):
            if not (isinstance(x, int) and not isinstance(x, bool) and 0 <= x < NREG):
                return f"#{k} bad register {x}"
        x, y = reg[a], reg[b]
        if x is None or y is None:
            return f"#{k} undefined source {ins}"
        if op == "+":
            r = x + y
        elif op == "-":
            r = x - y
        elif op == "*":
            r = x * y
        else:
            if x % y:
                return f"#{k} inexact division {x}/{y}"
            r = x // y
        if r <= 0 or r > p.limit:
            return f"#{k} value {r} out of range (limit {p.limit})"
        reg[d] = r
        need.discard(r)
    if need:
        return f"{len(need)} targets never produced, e.g. {sorted(need)[:3]}"
    return None


# ---------------------------------------------------------------- best-solution store
BEST_DIR = ROOT / "solutions"


def best_path(which: str = "scored") -> Path:
    return BEST_DIR / f"best_{which}.json"


def load_best(which: str = "scored") -> dict[str, list]:
    fn = best_path(which)
    return json.loads(fn.read_text(encoding="utf-8")) if fn.exists() else {}


def merge_into_best(new: dict[str, list], which: str = "scored", puzzles: list[Puzzle] | None = None) -> tuple[int, int]:
    """Validate every new program and keep it only if it is shorter. Returns (improved, saved_instructions)."""
    puzzles = puzzles or load_puzzles(which)
    byid = {p.id: p for p in puzzles}
    best = load_best(which)
    improved = saved = 0
    for pid, prog in new.items():
        err = check(byid[pid], prog)
        if err:
            print(f"[merge] {pid} INVALID, skipped: {err}")
            continue
        old = best.get(pid)
        if old is None or len(prog) < len(old):
            saved += (len(old) - len(prog)) if old else 0
            improved += 1
            best[pid] = prog
    BEST_DIR.mkdir(exist_ok=True)
    tmp = best_path(which).with_suffix(".tmp")
    tmp.write_text(json.dumps(best, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, best_path(which))
    return improved, saved


def score(sol: dict[str, list]) -> int:
    return sum(len(v) for v in sol.values())


def write_submission(sol: dict[str, list], fn: Path) -> int:
    """Validate everything, then write the Kaggle CSV. Returns the score."""
    puzzles = load_puzzles("scored")
    for p in puzzles:
        if p.id not in sol:
            raise SystemExit(f"missing {p.id}")
        err = check(p, sol[p.id])
        if err:
            raise SystemExit(f"{p.id}: {err}")
    fn.parent.mkdir(parents=True, exist_ok=True)
    with open(fn, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for p in puzzles:
            w.writerow([p.id, json.dumps(sol[p.id], separators=(",", ":"))])
    return score({p.id: sol[p.id] for p in puzzles})
