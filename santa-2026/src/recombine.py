"""Cross-lineage recombination: min-cost DAG extraction over a pooled hypergraph (MCM / e-graph style).

Every distinct public program for a puzzle (src/pool.py) contributes its computed values. Nodes = all those
values; hyperedges = EVERY recipe v = x op y among them (all pairs enumerated, not just the recipes the
programs used). A program is a selection of nodes, each with one recipe whose inputs are selected or given.

Search = destroy & repair with annealing:
  destroy  remove 1-3 values (or a value's private cone) from the current selection
  repair   rebuild only the targets that broke, by Knuth's hypergraph-Dijkstra (cost = new nodes), greedily
           target by target so later targets reuse what earlier ones added; then prune dead helpers
  accept   shorter always; equal often (plateau walk); +1 rarely
Improvements are scheduled into 48 registers and checked by the exact referee before they count.

  python src/recombine.py --secs 30                     # all puzzles, 30 s each, all cores, merge
  python src/recombine.py --secs 60 --ids scored_0031   # focus
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from calc import check, load_best, load_puzzles, merge_into_best, score
from osenv import default_workers
from pool import POOL
from scaffold import schedule, to_valueset


def build_graph(p, progs):
    """Pool values + every recipe among them. Returns (vals, idx, recipes[v] = [(op, x, y)], users[w] = [(v, k)])."""
    start = list(dict.fromkeys(p.start))
    U = set()
    for pr in progs:
        U |= set(to_valueset(p, pr)[0])
    U -= set(start)
    vals = start + sorted(U)
    idx = {v: i for i, v in enumerate(vals)}
    lim = p.limit
    recipes = defaultdict(list)
    n = len(vals)
    for i in range(n):
        x = vals[i]
        for j in range(i, n):
            y = vals[j]
            s = x + y
            if s in idx and s not in (x, y) and idx[s] >= len(start):
                recipes[idx[s]].append(("+", i, j))
            m = x * y
            if m <= lim and m in idx and m not in (x, y) and idx[m] >= len(start):
                recipes[idx[m]].append(("*", i, j))
            hi, lo, ih, il = (x, y, i, j) if x >= y else (y, x, j, i)
            if hi > lo:
                d = hi - lo
                if d in idx and idx[d] >= len(start) and d not in (hi, lo):
                    recipes[idx[d]].append(("-", ih, il))
                if hi % lo == 0:
                    q = hi // lo
                    if q in idx and idx[q] >= len(start) and q not in (hi, lo):
                        recipes[idx[q]].append(("/", ih, il))
    users = defaultdict(list)
    for v, rs in recipes.items():
        for k, (op, a, b) in enumerate(rs):
            users[a].append((v, k))
            if b != a:
                users[b].append((v, k))
    return vals, idx, recipes, users, len(start)


class Search:
    def __init__(self, p, progs, base, rng):
        self.p = p
        self.rng = rng
        self.vals, self.idx, self.recipes, self.users, self.ns = build_graph(p, progs)
        self.T = {self.idx[t] for t in set(p.targets) - set(p.start)}
        rec, pos = to_valueset(p, base)
        # current selection: node -> recipe (op, a, b) as node indices
        self.sel = {self.idx[v]: (op, self.idx[x], self.idx[y]) for v, (op, x, y) in rec.items()}
        self.pos = {self.idx[v]: q for v, q in pos.items()}
        self.base_len = len(base)

    # ------------------------------------------------------------ helpers
    def deps_ok(self, sel, D):
        """Nodes of sel whose recipe chain avoids D (computed in dependency order with memo)."""
        ok = {}
        ns = self.ns

        def good(v):
            if v < ns:
                return True
            if v in ok:
                return ok[v]
            if v in D or v not in sel:
                ok[v] = False
                return False
            ok[v] = None  # cycle guard
            op, a, b = sel[v]
            r = good(a) and good(b)
            ok[v] = bool(r)
            return ok[v]

        return {v for v in sel if good(v)}

    def prune(self, sel):
        sel = dict(sel)
        while True:
            used = set()
            for op, a, b in sel.values():
                used.add(a); used.add(b)
            dead = [v for v in sel if v not in self.T and v not in used]
            if not dead:
                return sel
            for v in dead:
                del sel[v]

    def repair(self, sel_ok, need, forbid, noise):
        """Add nodes so every node in `need` gets a recipe. Greedy per target, Knuth-Dijkstra each time."""
        sel = dict(sel_ok)
        order = list(need)
        self.rng.shuffle(order)
        for t in order:
            if t in sel:
                continue
            path = self.dijkstra(sel, t, forbid, noise)
            if path is None:
                return None
            sel.update(path)
        return sel

    def dijkstra(self, sel, goal, forbid, noise):
        ns = self.ns
        dist = {}
        heap = []
        for v in range(ns):
            dist[v] = 0.0
        for v in sel:
            dist[v] = 0.0
        done = set()
        parent = {}
        frontier = list(dist)
        for v in frontier:
            heap.append((0.0, v))
        heapq.heapify(heap)
        rnd = self.rng.random
        while heap:
            d, w = heapq.heappop(heap)
            if w in done:
                continue
            done.add(w)
            if w == goal:
                break
            for v, k in self.users.get(w, ()):
                if v in done or v in forbid:
                    continue
                op, a, b = self.recipes[v][k]
                if a not in done or b not in done:
                    continue
                c = 1.0 + dist[a] + (dist[b] if b != a else 0.0) + (noise * rnd() if noise else 0.0)
                if c < dist.get(v, math.inf):
                    dist[v] = c
                    parent[v] = (op, a, b)
                    heapq.heappush(heap, (c, v))
        if goal not in done:
            return None
        # collect the derivation tree of new nodes
        add, st = {}, [goal]
        while st:
            v = st.pop()
            if v < ns or v in sel or v in add:
                continue
            add[v] = parent[v]
            op, a, b = parent[v]
            st.append(a); st.append(b)
        return add

    def private_cone(self, sel, v):
        cons = defaultdict(set)
        for u, (op, a, b) in sel.items():
            cons[a].add(u); cons[b].add(u)
        D = {v}
        grow = True
        while grow:
            grow = False
            for u in list(D):
                if u < self.ns or u not in sel:
                    continue
                op, a, b = sel[u]
                for w in (a, b):
                    if w >= self.ns and w not in D and w not in self.T and cons[w] <= D:
                        D.add(w); grow = True
        return D

    # ------------------------------------------------------------ program
    def to_program(self, sel):
        vals = self.vals
        rec = {vals[v]: (op, vals[a], vals[b]) for v, (op, a, b) in sel.items()}
        # priority: old position when known, else just after its latest input
        pos = {}
        order = []
        seen = set(range(self.ns))
        pending = dict(sel)
        while pending:
            prog_made = False
            for v, (op, a, b) in list(pending.items()):
                if a in seen and b in seen:
                    pq = self.pos.get(v)
                    if pq is None:
                        pq = max(pos.get(vals[a], -1.0), pos.get(vals[b], -1.0)) + 0.01
                    pos[vals[v]] = pq
                    seen.add(v)
                    del pending[v]
                    prog_made = True
            if not prog_made:
                return None
        prog = schedule(self.p, rec, pos)
        if prog is None:
            # fallback priority: pure dependency order (latest-possible not attempted)
            return None
        return prog

    # ------------------------------------------------------------ main loop
    def run(self, secs, temp=0.15, noise=0.6):
        rng = self.rng
        cur = self.prune(self.sel)
        best_prog = None
        best_n = len(cur)
        t_end = time.time() + secs
        stats = defaultdict(int)
        while time.time() < t_end:
            helpers = [v for v in cur if v not in self.T]
            if not helpers:
                break
            r = rng.random()
            if r < 0.45:
                D = {rng.choice(helpers)}
            elif r < 0.75:
                D = self.private_cone(cur, rng.choice(list(cur)))
            else:
                D = set(rng.sample(helpers, min(len(helpers), rng.choice((2, 3)))))
            ok = self.deps_ok(cur, D)
            sel_ok = {v: cur[v] for v in ok}
            need = [t for t in self.T if t not in ok]
            new = self.repair(sel_ok, need, D, noise)
            stats["moves"] += 1
            if new is None:
                stats["fail"] += 1
                continue
            new = self.prune(new)
            delta = len(new) - len(cur)
            if delta < 0 or (delta == 0 and rng.random() < 0.7) or (delta == 1 and rng.random() < temp * 0.1):
                cur = new
                stats["acc"] += 1
                if len(cur) < best_n:
                    prog = self.to_program(cur)
                    if prog is not None and check(self.p, prog) is None and len(prog) < self.base_len and (best_prog is None or len(prog) < len(best_prog)):
                        best_prog, best_n = prog, len(cur)
                        stats["improved"] += 1
                    elif prog is None:
                        stats["sched_fail"] += 1
        return best_prog, stats


def work(args):
    p, progs, base, secs, seed = args
    t0 = time.time()
    s = Search(p, progs, base, random.Random(seed))
    tg = time.time() - t0
    prog, stats = s.run(secs)
    return p.id, prog, len(base), dict(stats), len(s.vals), sum(len(r) for r in s.recipes.values()), tg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=20)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--nomerge", action="store_true")
    a = ap.parse_args()
    with open(POOL, encoding="utf-8") as f:
        pool = json.load(f)
    best = load_best("scored")
    puzzles = [p for p in load_puzzles("scored") if p.id in pool]
    if a.ids:
        puzzles = [p for p in puzzles if p.id in set(a.ids)]
    t0 = time.time()
    res = {}
    agg = defaultdict(int)
    jobs = [(p, pool[p.id], best[p.id], a.secs, a.seed * 7919 + i) for i, p in enumerate(puzzles)]
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (pid, prog, n0, st, nv, ne, tg) in enumerate(ex.map(work, jobs, chunksize=1)):
            for k, v in st.items():
                agg[k] += v
            if prog:
                res[pid] = prog
                print(f"  {pid}: {n0} -> {len(prog)}   (pool {nv} values, {ne} recipes)", flush=True)
            if len(puzzles) <= 12 or (i + 1) % 50 == 0:
                print(f"  [{i + 1}/{len(puzzles)}] {pid} pool={nv} recipes={ne} graph={tg:.1f}s stats={st}" if len(puzzles) <= 12 else
                      f"  {i + 1}/{len(puzzles)} done {time.time() - t0:.0f}s, gain so far {sum(len(best[k]) - len(v) for k, v in res.items())}", flush=True)
    gain = sum(len(best[k]) - len(v) for k, v in res.items())
    print(f"recombine: {len(res)} puzzles improved, -{gain} total, {time.time() - t0:.0f}s, stats {dict(agg)}")
    if res and not a.nomerge:
        imp, saved = merge_into_best(res, "scored", puzzles=load_puzzles("scored"))
        print(f"best store: improved {imp}, saved {saved}; best total now {score(load_best('scored'))}")


if __name__ == "__main__":
    main()
