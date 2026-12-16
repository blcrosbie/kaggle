"""Hidden-factor miner: recover the generator's hidden intermediate values from the targets alone.

Puzzles are made by a hidden random program: many targets are  t = a*b + r  (or t = a*b - r) where a, b are
hidden mid-size values shared by several targets and r is a small "glue" value. So for the right offset r,
t - r is divisible by a shared hidden factor h. We factor t - r over a window of offsets (Pollard rho) and
rank divisors h by how many DIFFERENT targets they divide this way.

  python src/hidden.py scored_0616 --window 3000         # ranked candidates; checks against the frontier
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from collections import defaultdict

from calc import load_best, load_puzzles

SMALL_PRIMES = [p for p in range(2, 2000) if all(p % q for q in range(2, int(p ** 0.5) + 1))]


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in SMALL_PRIMES[:12]:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2; s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):  # deterministic for n < 3.3e24
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def rho(n: int) -> int:
    if n % 2 == 0:
        return 2
    while True:
        y, c, m = random.randrange(1, n), random.randrange(1, n), 128
        g = r = q = 1
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = math.gcd(q, n); k += m
            r *= 2
        if g == n:
            while True:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
                if g > 1:
                    break
        if g != n:
            return g


def factor(n: int, out: dict | None = None) -> dict:
    out = {} if out is None else out
    for p in SMALL_PRIMES:
        while n % p == 0:
            out[p] = out.get(p, 0) + 1; n //= p
        if p * p > n:
            break
    if n == 1:
        return out
    if is_prime(n):
        out[n] = out.get(n, 0) + 1
        return out
    d = rho(n)
    factor(d, out); factor(n // d, out)
    return out


def divisors(f: dict) -> list[int]:
    ds = [1]
    for p, e in f.items():
        ds = [d * p ** k for d in ds for k in range(e + 1)]
    return ds


def mine(targets, window: int, dmin_bits: int = 8):
    """h -> {target: (r, cofactor)} for divisors h of t - r, |r| <= window, h >= 2^dmin_bits, h <= cofactor."""
    hits: dict[int, dict[int, tuple[int, int]]] = defaultdict(dict)
    lo = 1 << dmin_bits
    for t in targets:
        for r in range(-window, window + 1):
            v = t - r
            if v <= lo * lo:
                continue
            for d in divisors(factor(v)):
                if d < lo or d * d > v:
                    continue
                prev = hits[d].get(t)
                if prev is None or abs(r) < abs(prev[0]):
                    hits[d][t] = (r, v // d)
    return hits


def poisson_tail(k: int, lam: float) -> float:
    """P(X >= k) for X ~ Poisson(lam)."""
    term = math.exp(-lam); cdf = 0.0
    for i in range(k):
        cdf += term; term *= lam / (i + 1)
    return max(1e-300, 1.0 - cdf)


def rank(hits, n: int, window: int, min_hits: int = 2):
    """(surprise, h) best first: surprise = -log10 P(chance alone gives this many target hits)."""
    out = []
    for h, m in hits.items():
        k = len(m)
        if k < min_hits or h < 4 * window:
            continue
        lam = n * min(1.0, (2 * window + 1) / h)
        out.append((-math.log10(poisson_tail(k, lam)), h))
    return sorted(out, reverse=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("id")
    ap.add_argument("--window", type=int, default=2000)
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    random.seed(1)
    p = next(q for q in load_puzzles() if q.id == a.id)
    T = sorted(set(p.targets) - set(p.start))
    hits = mine(T, a.window)
    ranked = rank(hits, len(T), a.window)
    # frontier's helper values, for checking
    prog = load_best().get(a.id, [])
    reg = [None] * 48; vals = set()
    for i, v in enumerate(p.start):
        reg[i] = v
    for op, x, y, d in prog:
        u, w = reg[x], reg[y]
        reg[d] = u + w if op == "+" else u - w if op == "-" else u * w if op == "*" else u // w
        vals.add(reg[d])
    print(f"{a.id}: {len(T)} targets, window +-{a.window}, {len(hits)} distinct divisors, "
          f"{len(ranked)} divide 2+ targets")
    found = 0
    for sc, h in ranked[: a.top]:
        k = len(hits[h])
        inF = h in vals
        found += inF
        ex = sorted(hits[h].items(), key=lambda kv: abs(kv[1][0]))[:3]
        print(f"  h={h:<14d} ({h.bit_length():2d}b) hits {k:2d} targets  surprise {sc:5.1f}   in frontier: {'YES' if inF else ' - '}   "
              + "  ".join(f"{t}={h}*{c}{r:+d}" for t, (r, c) in ex))
    print(f"top {a.top}: {found} are values the frontier program actually computes")


if __name__ == "__main__":
    sys.exit(main())
