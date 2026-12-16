# Santa 2026: The Elf Calculator (starter guide)

Competition: https://www.kaggle.com/competitions/santa-2026 · Final deadline **2027-01-28 23:59 UTC** · Team merge / entry deadline 2027-01-21.

---

## 1. What is this, in plain words?

You get 1,000 small puzzles. Each puzzle gives you:

* a few **starting numbers** (e.g. `[776, 1324, 1429]`),
* a list of **target numbers** (up to 32 of them, often huge, e.g. `146607961507`),
* a **value limit** (no number may ever exceed this),
* a calculator with **48 memory slots ("registers")**.

The calculator can do exactly one thing per step: take two numbers already in memory, `+ - × ÷` them, and
write the answer into a slot (overwriting what was there). Your job: write a **program** (a list of these steps)
that makes **every target appear in memory at least once**. Score = **total steps over all 1,000 puzzles. Lower wins.**

It's like the "make 24 from four cards" game, except the numbers are 10–18 digits long and you're trying to
make 30 of them with as few button presses as possible.

### The rules exactly

| Rule | Detail |
|---|---|
| Registers | 48 slots, `0..47`. Starting values sit in slots `0..k-1`; the rest start empty |
| Instruction | `["op", a, b, dst]` → `R[dst] = R[a] op R[b]`; both sources read before writing; `a == b` allowed; `dst` may equal `a`/`b` |
| Legal values | every result must be a **positive integer ≤ value_limit**. So `-` must give > 0, `/` must divide **exactly** |
| Targets | a target counts if it is a starting value or the result of **any** step (it can be overwritten later) |
| Limits | ≤ 4,096 steps and ≤ 128 KiB per program |
| Validity | **one invalid program → the whole submission is rejected** (no partial credit) |

### Toy example

Start `[3]`, targets `[1, 2, 5, 8]`:

```
["/",0,0,1]   R1 = 3/3 = 1
["-",0,1,2]   R2 = 3-1 = 2
["+",0,2,3]   R3 = 3+2 = 5
["+",0,3,4]   R4 = 3+5 = 8     → 4 steps, the minimum possible (one per target)
```

---

## 2. Scoreboard reality check (as of 2026-12-10)

| What | Total steps |
|---|---|
| Sample submission (dumb doubling) | 1,490,379 |
| Our v1 Python greedy (from scratch) | 242,973 |
| Our v2 C++ greedy (from scratch, practice-set ratio 7.8×) | ~210k est. |
| **Public frontier** (best per puzzle across public notebooks) | **124,799** ← our current submission |
| Leaderboard #1 | 122,282 |
| Proven lower bound (Victor Barbarich's notebook) | 29,703 |
| Trivial lower bound (1 step per target) | 26,898 |
| Community guess at the true optimum | 110k–120k |

Leaderboard on 2026-12-10 (5,360 teams): 124,799 ties with 171 teams; 383 teams are strictly better, and only 34 are below 124,000.
Every public notebook/dataset tops out at 124,799, so everything better than that is private search.
The public frontier moves ~20–50 instructions/day (e.g. 124,843 → 124,800 on Dec 10).

**Takeaways**
* The top ~20 teams are within 1% of each other. Everyone starts from the same public merge, and the race is
  about finding a few hundred extra steps of savings.
* The public frontier took ~450 hours of community compute to drop from 132k → 124.8k. Gains are slow and
  incremental. **Steady compute + good search moves wins.**
* Scoring is **deterministic** and our local validator matches Kaggle exactly (verified: 242,973 and 124,799 both matched).
  The leaderboard gives zero new information, so a submission is just a way to "bank" a better score.
  We get 100/day, far more than we need. **Submit whenever the local best improves.**

---

## 3. How to think about it (the key ideas)

1. **A program is a set of values.** Registers only decide *where* things live. Strip that away and a program is just
   "the set of numbers I computed, each = two earlier numbers with one operation". Shorter program = smaller set.
2. **Targets help build other targets.** In *shared* puzzles, targets come in clusters a few hundred apart
   (`10973744, 10974352, 10974650` …): build one "hub", then each neighbour is hub ± a small number.
   In *multiplicative* puzzles, targets are multiples/products of each other.
3. **Meet in the middle.** "Can I make `t` in 2 new steps?" = for every value `a` I have, is `t − a`, `t + a`, `t / a`, `a / t`
   … one step away? Put all one-step values in a hash set and look up. This is the workhorse of every good solver.
4. **Local search on the frontier (cut & regrow / LNS).** Take a good program, cut out one value plus the helpers that
   only it needed, and rebuild it from what's left with fewer new values. Accept equal-length changes too
   ("plateau walk") so the search keeps moving until a shorter program shows up.
5. **The 48-register limit rarely binds**, but it can. After any change, re-order the steps so no more than 48
   values are alive at once (live = still needed later).

Puzzle families (labelled only in `practice_puzzles.csv`): `tiny`, `independent` (random targets, hardest),
`shared` (clusters), `multiplicative`, `mixed`. Scored puzzles are unlabelled but look the same.

---

## 4. This folder

```
santa-2026/
  STARTER.md              ← you are here
  puzzles.csv             the 1,000 scored puzzles          (gitignored, from Kaggle)
  practice_puzzles.csv    200 labelled practice puzzles     (gitignored)
  sample_submission.csv                                    (gitignored)
  src/calc.py             puzzle loader, exact validator, best-per-puzzle store, CSV writer
  src/greedy.py           v1 solver (pure Python)
  src/run.py              run v1 in parallel
  src/osenv.py            OS detection (Windows/Linux), venv + compiler + Kaggle token lookup, C++ auto-build
  cpp/solver.cpp          v2 solver (C++: greedy + meet-in-the-middle + approximation)
  src/cpprun.py           run v2 in parallel (seeds/params), validate, merge
  src/merge_csv.py        merge ANY program CSVs (id,program; many rows per id OK) into the best store
  src/submit.py           write submissions/submission.csv from the best store; --go uploads if better
  cpp/lns.cpp             ★ our improver: value-set cut & regrow + annealing + 48-register scheduler
  src/lnsrun.py           run the lns binary over the best store in parallel (--secs per puzzle, --loop forever)
  scripts/daily.sh        refresh public sources → merge → N hours of LNS → submit if better
  scripts/public_sources.txt   which public notebooks/datasets to pull (outputs only, never their code)
  solutions/best_scored.json   ★ the asset: shortest valid program per puzzle (gitignored; back it up!)
  data/pub/…              downloaded public outputs (gitignored)
```

### Setup (once per machine)

Works on **Ubuntu** and **Windows 11**. The scripts find the venv, the compiler, and the Kaggle token themselves
(`src/osenv.py`), and they build the C++ binaries into `cpp/build/` (`lns`/`solver` on Linux, `.exe` on Windows)
the first time they're needed or whenever the `.cpp` changes. Don't copy binaries or a `.venv` between machines:
rebuild them on each one.

Ubuntu:

```bash
sudo apt install build-essential python3-venv unzip       # g++ (bits/stdc++.h + __int128: GCC or clang only)
cd santa-2026
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Windows 11 (PowerShell; or Git Bash with `source .venv/Scripts/activate`):

```powershell
# g++ from MSYS2 (MSVC can't build these sources): pacman -S mingw-w64-ucrt-x86_64-gcc, add C:\msys64\ucrt64\bin to PATH
cd santa-2026
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Both:

```bash
# Kaggle token: KAGGLE_API_TOKEN=... in kaggle/.env (loaded automatically), or `kaggle auth login`
# competition rules must be accepted on the website
python -m kaggle competitions download -c santa-2026 && unzip santa-2026.zip
python src/osenv.py            # shows what was detected (OS, venv, compiler, token, data) and builds cpp/build/*
```

### The loop

Every command below assumes the venv is **activated** (`source .venv/bin/activate` on Ubuntu,
`.venv\Scripts\Activate.ps1` on Windows), so `python` is the venv's Python on both.

**One command:** `./scripts/daily.sh 8` (refresh, merge, 8 h of search, submit only if better). Runs in bash on
Ubuntu and in Git Bash on Windows; it finds the venv itself, so it doesn't need activating.
The manual steps it wraps:

```bash
# 1. pull fresh public outputs and merge (cheap gains whenever the public frontier moves)
python -m kaggle kernels list --competition santa-2026 --sort-by dateRun --page-size 30
```

```bash
python -m kaggle kernels output <user>/<notebook> -p data/public/<notebook>
```

```bash
python src/merge_csv.py data/public            # a directory or a glob; works on both shells
```

# 2. run our own search (merges improvements automatically, never makes the store worse)
```bash
python src/cpprun.py --set practice --nomerge   # benchmark an idea first
```
```bash
python src/cpprun.py --set scored --seed 7 --noise 0.5   # then the real thing (new seed each run)
```

```bash
# 3. bank it
python src/submit.py            # dry run: writes + validates, prints score
```
```bash
python src/submit.py --go -m "what changed"
```

`--workers` defaults to every logical core on the machine (`os.cpu_count()`); pass a lower number to keep it usable.

`merge_into_best` validates every program with the exact referee before keeping it, so a broken solver
can never poison the submission.

---

## 5. Daily routine until Jan 28

1. **Morning:** refresh public outputs → merge → submit if better (5 min).
2. **Day/night:** keep all 16 cores busy running the improver on the store (later: freshest-changed programs first).
3. **Whenever best improves:** `submit.py --go`. One meaningful submission a day is plenty; we have 100.
4. **Weekly:** read the newest high-vote notebooks/discussions for new move types; benchmark on practice first.
5. **Before Jan 21:** decide on team merges (a merge = pooling best stores = instant gain for both sides).

## 6. Roadmap (biggest expected wins first)

- [x] Validator, best-store, submit pipeline, v1/v2 from-scratch solvers, public merge → 124,799
- [x] Own cut-&-regrow LNS (`cpp/lns.cpp`): value-set view, regrow with ≤2 new helpers, plateau walk,
      light annealing, 48-register scheduler. **Status 2026-12-10:** correct but too shallow. A 10 s × 1,000 sweep on the
      124,799 frontier found 0. On the Nov-20 snapshot it saved 9 of the 477 instructions the community later found
      (45 puzzles, 10 s each). Public engines already exhaust ≤2-helper regrows; the gains are deeper.
- [ ] Speed: cache the pair table (L1) across moves instead of rebuilding it every move (~10× more moves/sec)
- [ ] Multi-cut: cut two cones at once and regrow both (the second regrow may reuse the first one's helpers)
- [ ] Plateau walk + random restarts, prioritising programs that changed most recently
- [ ] Deeper regrow shapes: `(2,2) split` X = d1∘d2, Horner chains `((s∘c)∘b)∘a`, product near-misses `A×B±R`
- [ ] Register scheduler that squeezes "49–50 register" value sets into 48
- [ ] (Optional) GPU meet-in-the-middle for depth-4/5 regrows

## 7. Glossary

* **Frontier**: the per-puzzle best program across everything we've seen.
* **Helper**: a computed value that isn't a target; it exists only to build something else.
* **Cone**: a value plus all helpers that exist only for it.
* **LNS** (large neighbourhood search): repeatedly destroy part of a solution and repair it; keep if not worse.
* **Meet in the middle**: instead of searching all k-step programs, search k/2 from each side and match in a hash table.

## 8. Rules hygiene

Public notebooks/datasets are fair game (credit them). **Don't share code or solutions privately outside your team.**
Never commit `.env`, `kaggle.json`, or the CSV data (already gitignored).
