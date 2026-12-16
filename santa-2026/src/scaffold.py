"""Scaffold rework: "add one value, delete two (or more) helpers".

Most of a frontier program is a SHARED scaffold of helpers (each feeds several targets), which single-target
cut & regrow can't shrink. This move looks for one new value u that can stand in for several existing helpers:

  For every helper h, A(h) = values u such that EVERY consumer c of h can be rebuilt as c = u o x (or x o u)
  with x an existing value other than h. If one u lies in A(h1) and A(h2) and is itself one step from existing
  values, then adding u and deleting h1, h2 (plus whatever becomes dead) is a net gain of >= 1.
  Single deletions are also tried: they win when h's private cone (helpers only it used) has 2+ values.

Every candidate is rebuilt into a real program (topological order + 48-register allocation) and checked by the
exact referee before it is accepted. Accepted moves are applied repeatedly until a puzzle stops improving.

  python src/scaffold.py                       # all scored puzzles, all cores, merge improvements
  python src/scaffold.py --ids scored_0183     # a few
  python src/scaffold.py --nomerge             # report only
"""
from __future__ import annotations

import argparse
import heapq
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from calc import NREG, check, load_best, load_puzzles, merge_into_best, score
from osenv import default_workers

STATS = defaultdict(int)


def apply(op, x, y, lim):
    if op == "+":
        r = x + y
    elif op == "-":
        r = x - y
    elif op == "*":
        r = x * y
    else:
        if y == 0 or x % y:
            return None
        r = x // y
    return r if 0 < r <= lim else None


def inverses(c, x, lim):
    """All (u, op, u_first) with (u op x) == c if u_first else (x op u) == c, u legal."""
    out = []
    if c > x:
        out.append((c - x, "+", True))
    if c + x <= lim:
        out.append((c + x, "-", True))
    if x > c:
        out.append((x - c, "-", False))
    if c % x == 0:
        out.append((c // x, "*", True))
    if c * x <= lim:
        out.append((c * x, "/", True))
    if x % c == 0:
        out.append((x // c, "/", False))
    return out


# ---------------------------------------------------------------- program <-> value set
def to_valueset(p, prog):
    """rec: value -> (op, x, y), plus first-definition index used as scheduling priority."""
    reg = [None] * NREG
    for i, v in enumerate(p.start):
        reg[i] = v
    rec, pos = {}, {}
    start = set(p.start)
    for k, (op, a, b, d) in enumerate(prog):
        x, y = reg[a], reg[b]
        r = apply(op, x, y, p.limit)
        if r not in rec and r not in start:
            rec[r] = (op, x, y)
            pos[r] = float(k)
        reg[d] = r
    return rec, pos


def prune(rec, targets):
    """Drop non-target values nobody uses, until stable."""
    rec = dict(rec)
    while True:
        used = set()
        for op, x, y in rec.values():
            used.add(x); used.add(y)
        dead = [v for v in rec if v not in targets and v not in used]
        if not dead:
            return rec
        for v in dead:
            del rec[v]


def schedule(p, rec, pos):
    """Topological order (priority = old position) + register allocation. Returns a program or None."""
    start = list(p.start)
    have = set(start)
    deps = {}
    users = defaultdict(list)
    for v, (op, x, y) in rec.items():
        d = {u for u in (x, y) if u not in have}
        for u in (x, y):
            if u not in have and u not in rec:
                return None
        deps[v] = len(d)
        for u in d:
            users[u].append(v)
    heap = [(pos.get(v, 1e18), v) for v, n in deps.items() if n == 0]
    heapq.heapify(heap)
    order = []
    while heap:
        _, v = heapq.heappop(heap)
        order.append(v)
        for w in users[v]:
            deps[w] -= 1
            if deps[w] == 0:
                heapq.heappush(heap, (pos.get(w, 1e18), w))
    if len(order) != len(rec):
        return None  # cycle
    last = {}
    for i, v in enumerate(order):
        op, x, y = rec[v]
        last[x] = i; last[y] = i
    where = {v: i for i, v in enumerate(start)}
    free = list(range(len(start), NREG))
    # starting values never read can be overwritten right away
    for v in start:
        if v not in last:
            free.append(where[v])
    free.sort(reverse=True)
    prog = []
    for i, v in enumerate(order):
        op, x, y = rec[v]
        ra, rb = where[x], where[y]
        # sources whose last use is this step free their register before the write
        for u in {x, y}:
            if last.get(u) == i:
                free.append(where.pop(u))
        if not free:
            return None
        d = free.pop()
        prog.append([op, ra, rb, d])
        if last.get(v, -1) > i:
            where[v] = d
        else:
            free.append(d)  # never read again (a target nobody uses): register is reusable
    return prog


# ---------------------------------------------------------------- the move
def improve_once(p, prog, max_pairs=4000):
    lim = p.limit
    targets = set(p.targets) - set(p.start)
    rec, pos = to_valueset(p, prog)
    V = set(p.start) | set(rec)
    cons = defaultdict(set)
    for v, (op, x, y) in rec.items():
        cons[x].add(v); cons[y].add(v)

    desc_cache = {}

    def desc(v):
        if v not in desc_cache:
            out, st = set(), [v]
            while st:
                a = st.pop()
                for c in cons[a]:
                    if c not in out:
                        out.add(c); st.append(c)
            desc_cache[v] = out
        return desc_cache[v]

    def one_step(u, banned):
        """A recipe for u from existing values not in banned, or None."""
        for a in V:
            if a in banned:
                continue
            for b, op, bfirst in inverses(u, a, lim):
                if b in V and b not in banned:
                    return (op, b, a) if bfirst else (op, a, b)
        return None

    helpers = [h for h in rec if h not in targets]
    # A(h): u-values that rebuild every consumer of h without h. Map u -> [(h, {c: recipe})]
    cand = defaultdict(list)
    for h in helpers:
        C = cons[h]
        if not C:
            continue
        common = None
        recipes = {}
        for c in C:
            bad = desc(c) | {h, c}
            opts = {}
            for x in V:
                if x in bad:
                    continue
                for u, op, ufirst in inverses(c, x, lim):
                    if u in bad or u in opts:
                        continue
                    opts[u] = (op, u, x) if ufirst else (op, x, u)
            recipes[c] = opts
            common = set(opts) if common is None else common & set(opts)
            if not common:
                break
        if common:
            for u in common:
                if u == h:
                    continue
                cand[u].append((h, {c: recipes[c][u] for c in C}))

    def attempt(u, items):
        Del = {h for h, _ in items}
        STATS["try"] += 1
        newrec = {k: v for k, v in rec.items() if k not in Del}
        newpos = dict(pos)
        for h, rs in items:
            for c, r in rs.items():
                if c in Del:
                    continue
                newrec[c] = r
        if u in V:
            if u in Del:
                return None
        else:
            banned = set(Del)
            for h, rs in items:
                for c in rs:
                    banned |= desc(c) | {c}
            r = one_step(u, banned)
            if r is None:
                STATS["no_recipe"] += 1
                return None
            newrec[u] = r
            newpos[u] = min(pos[c] for _, rs in items for c in rs) - 0.5
        newrec = prune(newrec, targets)
        if len(newrec) >= len(rec):
            STATS["no_gain"] += 1
            return None
        out = schedule(p, newrec, newpos)
        if out is None:
            STATS["sched_fail"] += 1
            return None
        err = check(p, out)
        if err is not None:
            STATS["invalid"] += 1
            STATS.setdefault("err", err)
            return None
        if len(out) >= len(prog):
            STATS["no_gain2"] += 1
            return None
        return out

    # singles first (cheap, can win through pruning), then pairs sharing a NEW u
    tries = 0
    for u, items in cand.items():
        if u not in V and len(items) < 2:
            pass
        for it in items:
            out = attempt(u, [it])
            if out:
                return out
    for u, items in sorted(cand.items(), key=lambda kv: -len(kv[1])):
        if len(items) < 2 or u in V:
            continue
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                tries += 1
                if tries > max_pairs:
                    return None
                out = attempt(u, [items[i], items[j]])
                if out:
                    return out
    return None


def work(args):
    p, prog = args
    t0 = time.time()
    best = prog
    while True:
        out = improve_once(p, best)
        if not out:
            break
        best = out
    return p.id, (best if len(best) < len(prog) else None), len(prog), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--nomerge", action="store_true")
    a = ap.parse_args()
    puzzles = load_puzzles("scored")
    best = load_best("scored")
    if a.ids:
        puzzles = [p for p in puzzles if p.id in set(a.ids)]
    puzzles = [p for p in puzzles if p.id in best]
    t0 = time.time()
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (pid, out, n0, dt) in enumerate(ex.map(work, [(p, best[p.id]) for p in puzzles], chunksize=1)):
            if out:
                res[pid] = out
                print(f"  {pid}: {n0} -> {len(out)}  ({dt:.1f}s)", flush=True)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(puzzles)} done, {time.time() - t0:.0f}s, gain so far {sum(len(best[k]) - len(v) for k, v in res.items())}", flush=True)
    gain = sum(len(best[k]) - len(v) for k, v in res.items())
    print(f"scaffold: {len(res)} puzzles improved, -{gain} total, {time.time() - t0:.0f}s")
    if res and not a.nomerge:
        imp, saved = merge_into_best(res, "scored", puzzles=load_puzzles("scored"))
        print(f"best store: improved {imp}, saved {saved}; best total now {score(load_best('scored'))}")


if __name__ == "__main__":
    main()
