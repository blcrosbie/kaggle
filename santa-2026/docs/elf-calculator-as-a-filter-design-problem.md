# The Elf Calculator Is a Filter-Design Problem: Testing Methods From Hardware Design on Santa 2026

*Status: DRAFT. Not for posting yet. Nothing here beats the public frontier of 124,444 so far.
The results below are measured; nothing is estimated. This should only be posted if a method in it produces a gain.*

---

## TL;DR

* Santa 2026 is the same problem a chip designer solves when building a multiplierless FIR filter: compute a set
  of required numbers (targets / filter coefficients) using the fewest two-input operations (adders), sharing
  intermediate results. This problem is called **Multiple Constant Multiplication (MCM)**. Related cousins are
  *addition sequences* (cryptography) and *DAG extraction from e-graphs* (compilers).
* We measured where the instructions go in the 124,444 frontier. **One-target-at-a-time search can't reach most
  of the cost:** 18.4k of the 26.9k targets cost only 1 to 2 instructions of their own, while 57k of the 97.5k
  helper values feed two or more targets.
* We built and ran three searches that act on that shared structure, with every candidate checked by an exact
  referee:
  1. **Scaffold swap:** add one value, delete two shared helpers.
  2. **Cross-lineage recombination:** min-cost DAG extraction over a hypergraph pooled from every public
     program, using Knuth's hypergraph Dijkstra inside destroy & repair.
  3. **Deep single-target LNS:** for comparison, 10 minutes per puzzle on the 100 puzzles with the most room left.
* **All three found zero improvements on all 1,000 puzzles.** The negative results show *why* the frontier is
  stuck, which is useful to anyone deciding where to spend compute.

---

## 1. The analogy, made exact

| Santa 2026 | Multiplierless filter (MCM) | Compiler (e-graph extraction) |
|---|---|---|
| starting values | the input sample `x` | leaf terms |
| target numbers | filter coefficients `c_i · x` | expressions to compute |
| one instruction `R[d] = R[a] op R[b]` | one adder/subtractor (+ free shifts) | one e-node |
| helper value used by several targets | shared partial product ("fundamental") | common subexpression |
| score = total instructions | adder count = silicon area | DAG cost (shared nodes counted once) |
| 48 registers | pipeline registers / fan-out limits | register pressure |

Two differences change which methods carry over:

* **No free shifts.** In MCM, `x·2^k` costs nothing, so the search space is "odd fundamentals" up to a few bits
  wider than the targets, and exact ILP/SAT methods enumerate it ([Kumm et al., arXiv:1912.04210](https://arxiv.org/abs/1912.04210);
  [Garcia & Volkova, arXiv:2210.02742](https://arxiv.org/abs/2210.02742); [PBS formulation, arXiv:1011.2685](https://arxiv.org/abs/1011.2685)).
  Here a multiply is a full instruction, and values are 40 to 60 bits, so exhaustive enumeration of
  intermediates is impossible. The exact MCM papers themselves report scaling to about 10 to 32 bits.
* **Multiply and divide are available.** That makes the reachable set grow multiplicatively, which is why
  targets of ~2^58 can be hit in about 4 to 8 instructions each.

## 2. Where the 124,444 instructions go

Measured on the frontier programs (1,000 scored puzzles):

* 26,898 instructions are unavoidable (one per target). The other **97,546 are helpers**.
* Each target's *private* cone (helpers that exist only for that target):

  | private cone size | 1 (built in 1 step) | 2 | 3 | 4 | 5 | 6 | 7+ |
  |---|---|---|---|---|---|---|---|
  | targets | 10,610 | 7,789 | 4,277 | 2,257 | 1,195 | 567 | 203 |

* Helpers by how many values consume them: 1 consumer 40,586 · 2 consumers 26,608 · 3 consumers 13,846 ·
  4 consumers 7,664 · 5+ consumers 8,841.
* 61% of all helpers sit in puzzles whose largest target is 50 or more bits.
* Only 1 instruction in the whole frontier recomputes a value. Register pressure is not where the cost is.

**Reading:** the frontier is a *shared scaffold* plus cheap per-target finishing steps. Classic cut & regrow
removes one target's private cone and rebuilds it, but most private cones are already 1 or 2 instructions, so
there is nothing left to save there. The savings, if any exist, are in the scaffold.

## 3. Method A: scaffold swap ("add one, delete two")

From MCM heuristics that pick a new fundamental by its benefit to *many* coefficients at once (Hcub-style).

For every helper `h`, compute `A(h)` = every value `u` such that **every** consumer `c` of `h` can be rebuilt
as `c = u op x` with an existing `x ≠ h`. Any `u` in `A(h1) ∩ A(h2)` that is itself one step from existing
values gives: add `u`, delete `h1` and `h2` (and whatever becomes dead), net −1 or better.
Implementation: `src/scaffold.py` (hash intersections; exhaustive per puzzle).

**Result: 0 improvements on 1,000 puzzles (11 minutes on 11 cores).** Breakdown on the hardest puzzle
(`scored_0183`, 265 instructions): ~15k candidate stand-ins exist that could replace 2 to 5 helpers each, but
**99.8% can only be built from the very values they would replace** (a cycle). The survivors are like-for-like
swaps, never net gains.

## 4. Method B: cross-lineage recombination as DAG extraction

From e-graph extraction ([e-boost, arXiv:2508.13020](https://arxiv.org/abs/2508.13020); cycles in extraction,
[arXiv:2612.04180](https://arxiv.org/abs/2612.04180)) and Gustafsson's Steiner-hypertree view of MCM.

* Pool **every** distinct public program per puzzle, not just the shortest (`src/pool.py`): 7,441 extra
  programs, 3 to 15 per puzzle (median 8). Per puzzle, the pool holds about 175 values (median) that the best
  program does not use.
* Hypergraph: nodes = all pooled values; hyperedges = **every** recipe `v = x op y` among them, found by
  enumerating all pairs. So a value can be rebuilt with a recipe *no program ever used*.
* Search (`src/recombine.py`): destroy 1 to 3 values or a private cone, then repair only the targets that broke,
  using Knuth's generalization of Dijkstra to hypergraphs (cost = new nodes), greedily per target so later
  targets reuse earlier additions. Prune dead helpers. Anneal (accept equal 70%, +1 rarely). Schedule into
  48 registers and check with the exact referee.

**Result: 0 improvements on 1,000 puzzles** (20 s each, 28 minutes on 12 cores; 6.0M destroy & repair moves, 0.88M accepted plateau moves, 3.4M repairs impossible inside the pool).

Why it is hard: the pooled graphs have only ~3.5 recipes per value. Random 58-bit numbers from *different*
lineages almost never combine into each other's values, so lineages can't be mixed below the target level.
Taking one target's construction from lineage B means bringing B's scaffold along, which costs more than it saves.

## 5. Method C (baseline): deeper single-target search

The incumbent approach, given far more time: value-set cut & regrow (≤3 new helpers, with meet-in-the-middle)
plus shared-helper elimination, at **10 minutes per puzzle** on the 100 puzzles with the most room left, then
3 full 20-second passes over all 1,000 puzzles.
**Result: 0 improvements in about 4.5 hours of 12-core compute.**

## 6. What the evidence says

* The public frontier is a deep local optimum for every neighbourhood we could build from it: single-cone
  regrow, shared-helper elimination, scaffold swap, and cross-lineage recombination.
* An earlier counting estimate (about 220 to 235 instructions vs 265 on the hardest puzzle) assumed each
  instruction over a 48-value pool adds about 12 bits of reach. **Measured, it adds about 6.** From scored_0848's
  own mid-program registers, level 1 has 3,182 new values and level 2 has 238k, not millions, because most products
  overflow the 60-bit limit. That makes the estimate wrong; see section 6b.
* The analogue in the very-large-constant multiplication literature ([arXiv:2205.10591](https://arxiv.org/abs/2205.10591),
  [arXiv:2605.23998](https://arxiv.org/abs/2605.23998)) is **decompose, optimize, reconstruct**: choose a common
  radix scaffold for all targets *before* building any target. Section 6b tests this.

## 6b. Method D: a table-based constructor? Measured before building

The construction from [Saranurak & Jindal, arXiv:1212.2549](https://arxiv.org/abs/1212.2549) builds a table of
small values once, then reconstructs each target by repeated multiply-and-add over k-bit blocks. It is
asymptotically optimal for a single integer. We measured it against this problem before writing it:

| Measurement (hardest class, ~59-bit targets) | Result |
|---|---|
| Frontier cost | 8.3 instr/target, about **7.1 target bits per instruction** |
| Table + multiply-and-add, table capped by 48 registers | about **3 to 6 bits per instruction**, so it loses outright |
| Exact min-cost probe (MITM, all shapes to cost 4, chain shapes to 6) from the frontier's own registers halfway through scored_0848 | 6 of 6 remaining targets need **more than 6** instructions standalone |
| Register pressure in frontier programs | 109 of 139 puzzles with 60-bit targets keep 46 or more of 48 registers live |
| Anatomy of a frontier program | each target is about `(30-bit) × (30-bit) ± correction`, factors shared by 2 to 3 targets, built by search, not by any radix |

So 7 bits per instruction is already close to what *standalone* tree construction over a full register file
gives. The frontier's edge is fine-grained sharing between targets, and only search finds that.

**Basin test** (`src/basin.py`): we built 12 puzzles from scratch with our constructor, then ran our LNS on them
for 20 minutes each.

| Puzzle class | Scratch → after LNS | Frontier |
|---|---|---|
| Small targets (≤ 20 bits), 3 puzzles | reaches the frontier exactly (16, 18, 24) | 16, 18, 24 |
| 30 to 40 bit, 4 puzzles | 99 to 146, stalls after about 2 minutes | 85 to 108 (+14 to +38) |
| 50 to 60 bit, 5 puzzles | 194 to 351, stalls | 111 to 234 (+54 to +117) |

The LNS plateaus within a few rounds, 30% to 75% above the frontier on large puzzles. **The bottleneck is the
improvement engine, not the starting construction.** A new constructor fed into our current LNS cannot reach
124k, let alone beat it.

## 7. Reproduce

```bash
python src/pool.py --slack 100           # pool every public program per puzzle
python src/scaffold.py --nomerge         # Method A
python src/recombine.py --secs 20        # Method B
python src/lnsrun.py --secs 600 --ids …  # Method C (cut & regrow; LNS_DEEP / LNS_ELIM env vars)
```

Every program any of these tools writes is checked by an exact referee (`src/calc.py: check`) before it can
reach the submission.

## References

* Voronenko & Püschel, *Multiplierless Multiple Constant Multiplication* (Hcub), ACM TALG 2007.
* Kumm, Volkova et al., *Design of Optimal Multiplierless FIR Filters*, [arXiv:1912.04210](https://arxiv.org/abs/1912.04210)
* Garcia & Volkova, *Towards the Multiple Constant Multiplication at Minimal Hardware Cost*, [arXiv:2210.02742](https://arxiv.org/abs/2210.02742)
* *Optimally Solving the MCM Problem Using Pseudo-Boolean Satisfiability*, [arXiv:1011.2685](https://arxiv.org/abs/1011.2685)
* *Multiplierless Design of Very Large Constant Multiplications in Cryptography*, [arXiv:2205.10591](https://arxiv.org/abs/2205.10591)
* *Decompose, Optimize, and Reconstruct: Very Large Constant Multiplication at Scale*, [arXiv:2605.23998](https://arxiv.org/abs/2605.23998)
* *e-boost: Boosted E-Graph Extraction with Adaptive Heuristics and Exact Solving*, [arXiv:2508.13020](https://arxiv.org/abs/2508.13020)
* *Not All E-Graph Cycles Are Equal: Identifying Removable Cycles for Extraction*, [arXiv:2612.04180](https://arxiv.org/abs/2612.04180)
* Schkufza, Sharma & Aiken, *Stochastic Superoptimization* (STOKE), [arXiv:1211.0557](https://arxiv.org/abs/1211.0557)
