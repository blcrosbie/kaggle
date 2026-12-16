"""v1 greedy solver (pure Python + numpy).

Idea: keep a pool of values sitting in registers. Repeatedly:
  1. emit any remaining target that is ONE instruction away from the pool,
  2. else any target TWO away (pool op L1, where L1 = everything one step away),
  3. else any target THREE away (L1 op L1, or pool op (pool op L1)),
  4. else build the smallest remaining target by approximation:
       t ~= c*d (c, d cheap) then fix the residual r = |t - c*d| recursively.
Registers are recycled least-recently-used when all 48 are full.
"""
from __future__ import annotations

import math
import sys

import numpy as np

from calc import NREG, Puzzle


def inverses(t: int, a: int):
    """Yield (b, op, x_is_a_first) such that (a op b) or (b op a) == t."""
    if t > a:
        yield t - a, "+", True            # a + b
    if a > t:
        yield a - t, "-", True            # a - b
    yield t + a, "-", False               # b - a
    if t % a == 0:
        yield t // a, "*", True           # a * b
    if a % t == 0:
        yield a // t, "/", True           # a / b
    yield t * a, "/", False               # b / a


def apply(op, x, y):
    if op == "+":
        return x + y
    if op == "-":
        return x - y if x > y else None
    if op == "*":
        return x * y
    return x // y if x % y == 0 else None


class Machine:
    def __init__(self, p: Puzzle, K: float = 6.0):
        self.p = p
        self.limit = p.limit
        self.reg: list[int | None] = [None] * NREG
        self.where: dict[int, int] = {}
        self.last = [0] * NREG
        self.clock = 0
        for i, v in enumerate(p.start):
            self.reg[i] = v
            self.where.setdefault(v, i)
        self.prog: list[list] = []
        self.remaining = set(p.targets) - set(p.start)
        self.protect: dict[int, int] = {}
        self.K = K
        self._l1 = None

    # ------------------------------------------------------------ registers
    def touch(self, v):
        self.clock += 1
        self.last[self.where[v]] = self.clock

    def emit(self, op, x, y) -> int:
        r = apply(op, x, y)
        assert r is not None and 0 < r <= self.limit, (op, x, y, r)
        assert x in self.where and y in self.where
        if r in self.where:
            return r
        ra, rb = self.where[x], self.where[y]
        self.touch(x)
        self.touch(y)
        free = [i for i in range(NREG) if self.reg[i] is None]
        if free:
            d = free[0]
        else:
            cands = [i for i in range(NREG) if self.reg[i] not in self.protect]
            d = min(cands, key=lambda i: self.last[i])
            old = self.reg[d]
            del self.where[old]
        self.reg[d] = r
        self.where[r] = d
        self.clock += 1
        self.last[d] = self.clock
        self.prog.append([op, ra, rb, d])
        self.remaining.discard(r)
        self._l1 = None
        return r

    def pool(self):
        return list(self.where.keys())

    # ------------------------------------------------------------ search
    def one_step(self, t):
        W = self.where
        for a in W:
            for b, op, afirst in inverses(t, a):
                if b in W:
                    return (op, a, b) if afirst else (op, b, a)
        return None

    def L1(self):
        """dict value -> (op, x, y) for values one instruction from the pool."""
        if self._l1 is not None:
            return self._l1
        P = self.pool()
        W = self.where
        lim = self.limit
        d = {}
        for i, x in enumerate(P):
            for y in P[i:]:
                s = x + y
                if s <= lim and s not in W and s not in d:
                    d[s] = ("+", x, y)
                m = x * y
                if m <= lim and m not in W and m not in d:
                    d[m] = ("*", x, y)
                hi, lo = (x, y) if x >= y else (y, x)
                if hi > lo:
                    s = hi - lo
                    if s not in W and s not in d:
                        d[s] = ("-", hi, lo)
                if hi % lo == 0:
                    s = hi // lo
                    if s not in W and s not in d:
                        d[s] = ("/", hi, lo)
        self._l1 = d
        self._l1_arr = np.array(sorted(d.keys()), dtype=np.int64) if d else np.zeros(0, np.int64)
        return d

    def two_step(self, t):
        """t = a op v with a in pool and v in L1  ->  plan [(op,x,y) for v, then for t]."""
        L = self.L1()
        for a in self.where:
            for b, op, afirst in inverses(t, a):
                if b in L:
                    return [L[b], (op, a, b) if afirst else (op, b, a)]
        if t % 2 == 0 and t // 2 in L:
            v = t // 2
            return [L[v], ("+", v, v)]
        r = math.isqrt(t)
        if r * r == t and r in L:
            return [L[r], ("*", r, r)]
        return None

    def three_step(self, t):
        L = self.L1()
        arr = self._l1_arr
        if len(arr):
            # (i) t = v op w, both v, w in L1
            tt = np.int64(t)
            for cand, op, vfirst in (
                (tt - arr, "+", True),
                (arr - tt, "-", True),   # v - w = t  ->  w = v - t
                (arr + tt, "-", False),  # w - v = t  ->  w = v + t
            ):
                ok = cand > 0
                idx = np.searchsorted(arr, cand)
                idx = np.minimum(idx, len(arr) - 1)
                hit = ok & (arr[idx] == cand)
                if hit.any():
                    k = int(np.argmax(hit))
                    v, w = int(arr[k]), int(cand[k])
                    if v != w or op == "+":
                        plan = [L[v]] + ([L[w]] if w != v else [])
                        return plan + [(op, v, w) if vfirst else (op, w, v)]
            div = arr[(arr > 0) & (t % np.maximum(arr, 1) == 0)]
            for v in div.tolist():
                w = t // v
                if w in L:
                    return [L[v]] + ([L[w]] if w != v else []) + [("*", v, w)]
        # (ii) t = a op w, w two steps away
        for a in list(self.where):
            for b, op, afirst in inverses(t, a):
                if b > self.limit:
                    continue
                pl = self.two_step(b)
                if pl:
                    return pl + [(op, a, b) if afirst else (op, b, a)]
        return None

    # ------------------------------------------------------------ build
    def hold(self, vals):
        for v in vals:
            self.protect[v] = self.protect.get(v, 0) + 1

    def release(self, vals):
        for v in vals:
            n = self.protect.get(v, 0) - 1
            if n <= 0:
                self.protect.pop(v, None)
            else:
                self.protect[v] = n

    def run_plan(self, plan):
        vals = [v for op, x, y in plan for v in (x, y)]
        self.hold(vals)
        for op, x, y in plan:
            self.emit(op, x, y)
        self.release(vals)

    def est(self, r: int) -> float:
        if r in self.where:
            return 0.0
        if self._l1 is not None and r in self._l1:
            return 1.0
        return 1.5 + r.bit_length() / self.K

    def build(self, t: int, depth: int = 0) -> None:
        if t in self.where:
            return
        s = self.one_step(t)
        if s:
            self.emit(*s)
            return
        for f in (self.two_step, self.three_step):
            pl = f(t)
            if pl:
                self.run_plan(pl)
                return
        if depth > 30:
            return self.binary(t)
        L = self.L1()
        vals = list(self.where.keys()) + list(L.keys())
        cost = [0] * len(self.where) + [1] * len(L)
        order = np.argsort(np.array(vals, dtype=np.float64))
        V = np.array(vals, dtype=np.float64)[order]
        C = np.array(cost)[order]
        Vi = [vals[i] for i in order]
        best = None  # (score, kind, c, d, p)
        # additive: nearest single value
        k = int(np.searchsorted(V, t))
        for j in (k - 1, k):
            if 0 <= j < len(Vi):
                c = Vi[j]
                r = abs(t - c)
                if 0 < r < t and c <= self.limit:
                    sc = C[j] + 1 + self.est(r)
                    if best is None or sc < best[0]:
                        best = (sc, c, None, c)
        # multiplicative: c * d near t
        q = t / np.maximum(V, 1)
        ks = np.searchsorted(V, q)
        for off in (-1, 0):
            js = np.clip(ks + off, 0, len(V) - 1)
            prod = V * V[js]
            gap = np.abs(prod - t)
            okm = (V >= 2) & (V[js] >= 2) & (prod <= self.limit * 1.0000001) & (gap < t)
            score = C + C[js] + 1 + np.where(gap / t < 1e-15, 0, 1 + 1.5 + np.log2(np.maximum(gap, 1)) / self.K)
            score = np.where(okm, score, np.inf)
            for i in np.argsort(score)[:8]:
                if not np.isfinite(score[i]):
                    break
                c, d = Vi[i], Vi[int(js[i])]
                p = c * d
                if p > self.limit:
                    continue
                r = abs(t - p)
                if r >= t:
                    continue
                sc = C[i] + C[int(js[i])] + 1 + (0 if r == 0 else 1 + self.est(r))
                if best is None or sc < best[0]:
                    best = (sc, c, d, p)
        if best is None:
            return self.binary(t)
        _, c, d, p = best
        L = self.L1()
        plan = [] if c in self.where else [L[c]]
        if d is not None:
            if d not in self.where and d != c:
                plan.append(L[d])
            plan.append(("*", c, d))
        self.run_plan(plan)
        self.hold([p])
        r = abs(t - p)
        if r:
            self.build(r, depth + 1)
            if t not in self.where:
                self.emit("+", p, r) if t > p else self.emit("-", p, r)
        self.release([p])

    def binary(self, t: int):
        """Always-works fallback: double-and-add from 1."""
        if t in self.where:
            return
        if 1 not in self.where:
            a = next(iter(self.where))
            self.emit("/", a, a)
        if t == 1:
            return
        h = t // 2
        self.hold([1])
        if h > 1:
            self.build(h, 31)
        self.hold([h])
        self.emit("+", h, h)
        self.release([h])
        if t & 1:
            self.emit("+", 2 * h, 1)
        self.release([1])

    # ------------------------------------------------------------ driver
    def solve(self):
        while self.remaining:
            progressed = True
            while progressed and self.remaining:
                progressed = False
                for t in sorted(self.remaining):
                    s = self.one_step(t)
                    if s:
                        self.emit(*s)
                        progressed = True
            if not self.remaining:
                break
            done = False
            for f in (self.two_step, self.three_step):
                for t in sorted(self.remaining):
                    pl = f(t)
                    if pl:
                        self.run_plan(pl)
                        done = True
                        break
                if done:
                    break
            if done:
                continue
            self.build(min(self.remaining))
        return self.prog


def solve(p: Puzzle, K: float = 6.0) -> list:
    sys.setrecursionlimit(10000)
    return Machine(p, K).solve()
