// Elf Calculator solver v2: greedy + exact meet-in-the-middle search + approximation fallback.
//
// Build:  automatic: src/osenv.py compiles to cpp/build/solver[.exe] when missing/stale
//         (by hand: g++ -O2 -std=c++17 -o cpp/build/solver cpp/solver.cpp; add .exe -static on Windows/MinGW)
// Usage:  solver in.txt out.txt [seed] [K] [B0] [maxexact]
//   in.txt : first line N, then per puzzle: id nstart s... ntargets t... limit
//   out.txt: per puzzle one line: id <JSON program>
//
// Cost levels (instructions needed from the current register pool P):
//   L1 = P op P              (1)
//   S2 = P op L1, L1 op self (2)
//   exact(t) tries forms up to cost 5 by meet-in-the-middle hash lookups.
// When no exact form is found: t ~= A*B (+/-R) or Horner t = Q*B + R, recurse on the parts.
#include <bits/stdc++.h>
using namespace std;
typedef unsigned long long u64;
typedef __int128 i128;

static const int NREG = 48;
static bool dbg = getenv("SOLVER_DEBUG") != nullptr;
static int keepSmall = getenv("SOLVER_KEEPSMALL") ? atoi(getenv("SOLVER_KEEPSMALL")) : 0;  // protect values of <= this many bits from eviction

struct Rec { u64 x, y; char op; };

static inline u64 hmix(u64 k) { k ^= k >> 31; k *= 0x9E3779B97F4A7C15ULL; k ^= k >> 29; return k; }

struct HMap {
    vector<u64> keys; vector<uint32_t> vals; u64 mask = 0; size_t n = 0;
    void init(size_t cap) { size_t c = 16; while (c < cap * 2) c <<= 1; keys.assign(c, 0); vals.assign(c, 0); mask = c - 1; n = 0; }
    void clear() { std::fill(keys.begin(), keys.end(), 0); n = 0; }
    bool insert(u64 k, uint32_t v) {
        if ((n + 1) * 2 > keys.size()) { grow(); }
        u64 i = hmix(k) & mask;
        while (keys[i]) { if (keys[i] == k) return false; i = (i + 1) & mask; }
        keys[i] = k; vals[i] = v; n++; return true;
    }
    inline long long find(u64 k) const {
        u64 i = hmix(k) & mask;
        while (keys[i]) { if (keys[i] == k) return vals[i]; i = (i + 1) & mask; }
        return -1;
    }
    void grow() {
        vector<u64> ok = keys; vector<uint32_t> ov = vals;
        size_t c = keys.size() * 2; keys.assign(c, 0); vals.assign(c, 0); mask = c - 1; n = 0;
        for (size_t i = 0; i < ok.size(); i++) if (ok[i]) insert(ok[i], ov[i]);
    }
};

// candidate b such that (a op b) or (b op a) == t; afirst tells operand order
struct Inv { u64 b; char op; bool afirst; };
static inline int inverses(u64 t, u64 a, u64 lim, Inv* out) {
    int n = 0;
    if (a < t) out[n++] = {t - a, '+', true};
    if (a > t) out[n++] = {a - t, '-', true};
    if ((i128)t + a <= lim) out[n++] = {t + a, '-', false};
    if (t % a == 0) out[n++] = {t / a, '*', true};
    if (a % t == 0) out[n++] = {a / t, '/', true};
    if ((i128)t * a <= lim) out[n++] = {t * a, '/', false};
    return n;
}
static inline Rec mkrec(const Inv& v, u64 a) { return v.afirst ? Rec{a, v.b, v.op} : Rec{v.b, a, v.op}; }

static inline bool applyop(char op, u64 x, u64 y, u64 lim, u64& r) {
    switch (op) {
        case '+': if ((i128)x + y > lim) return false; r = x + y; return true;
        case '-': if (x <= y) return false; r = x - y; return true;
        case '*': if ((i128)x * y > lim) return false; r = x * y; return true;
        default: if (x % y) return false; r = x / y; return r > 0;
    }
}

struct Params { u64 seed = 1; double K = 4.0, B0 = 20.0; int maxexact = 5; double noise = 0.0; };

struct Machine {
    Params prm; mt19937_64 rng;
    u64 lim; u64 reg[NREG]; long long last[NREG]; long long clk = 0;
    vector<array<int, 4>> prog; vector<char> progop;
    set<u64> rem;
    map<u64, int> prot;
    // derived sets
    bool dirty = true;
    vector<u64> P; HMap Ph;
    HMap L1h; vector<Rec> L1r; vector<u64> L1v;
    HMap S2h; vector<Rec> S2r; vector<u64> S2v;

    Machine(const vector<u64>& start, const vector<u64>& targets, u64 limit, Params p) : prm(p), rng(p.seed), lim(limit) {
        for (int i = 0; i < NREG; i++) { reg[i] = 0; last[i] = 0; }
        for (size_t i = 0; i < start.size(); i++) reg[i] = start[i];
        for (u64 t : targets) rem.insert(t);
        for (u64 s : start) rem.erase(s);
        Ph.init(64); L1h.init(8192); S2h.init(1 << 20);
    }

    int regof(u64 v) const { for (int i = 0; i < NREG; i++) if (reg[i] == v) return i; return -1; }
    bool inP(u64 v) { rebuild(); return Ph.find(v) >= 0; }

    void hold(u64 v) { prot[v]++; }
    void release(u64 v) { auto it = prot.find(v); if (it != prot.end() && --it->second <= 0) prot.erase(it); }

    // emit one instruction (x, y must be in registers). Returns result.
    u64 emit(const Rec& r) {
        u64 v; bool ok = applyop(r.op, r.x, r.y, lim, v);
        if (!ok) { fprintf(stderr, "bad emit %llu %c %llu\n", r.x, r.op, r.y); exit(2); }
        if (regof(v) >= 0) return v;
        int a = regof(r.x), b = regof(r.y);
        if (a < 0 || b < 0) { fprintf(stderr, "operand missing %llu %c %llu\n", r.x, r.op, r.y); exit(3); }
        last[a] = ++clk; last[b] = ++clk;
        int d = -1;
        for (int i = 0; i < NREG; i++) if (!reg[i]) { d = i; break; }
        if (d < 0) {
            // eviction: LRU, but with SOLVER_KEEPSMALL=b values of <= b bits (the multipliable "table") go last
            long long bl = LLONG_MAX;
            for (int i = 0; i < NREG; i++) {
                if (prot.count(reg[i])) continue;
                long long key = last[i];
                if (keepSmall && 64 - __builtin_clzll(reg[i]) <= keepSmall) key += (long long)1 << 40;
                if (key < bl) { bl = key; d = i; }
            }
            if (d < 0) { fprintf(stderr, "all registers protected\n"); exit(4); }
        }
        reg[d] = v; last[d] = ++clk;
        prog.push_back({0, a, b, d}); progop.push_back(r.op);
        rem.erase(v);
        dirty = true;
        return v;
    }
    void run(const vector<Rec>& plan) {
        for (auto& r : plan) { hold(r.x); hold(r.y); }
        for (auto& r : plan) emit(r);
        for (auto& r : plan) { release(r.x); release(r.y); }
    }

    void rebuild() {
        if (!dirty) return;
        dirty = false;
        P.clear(); Ph.clear();
        for (int i = 0; i < NREG; i++) if (reg[i] && Ph.insert(reg[i], P.size())) P.push_back(reg[i]);
        L1h.clear(); L1r.clear(); L1v.clear();
        auto addL1 = [&](u64 v, Rec r) { if (Ph.find(v) >= 0) return; if (L1h.insert(v, L1r.size())) { L1r.push_back(r); L1v.push_back(v); } };
        for (size_t i = 0; i < P.size(); i++) for (size_t j = i; j < P.size(); j++) {
            u64 x = P[i], y = P[j], v;
            if (applyop('+', x, y, lim, v)) addL1(v, {x, y, '+'});
            if (applyop('*', x, y, lim, v)) addL1(v, {x, y, '*'});
            u64 hi = max(x, y), lo = min(x, y);
            if (applyop('-', hi, lo, lim, v)) addL1(v, {hi, lo, '-'});
            if (applyop('/', hi, lo, lim, v)) addL1(v, {hi, lo, '/'});
        }
        S2h.clear(); S2r.clear(); S2v.clear();
        auto addS2 = [&](u64 v, Rec r) { if (Ph.find(v) >= 0 || L1h.find(v) >= 0) return; if (S2h.insert(v, S2r.size())) { S2r.push_back(r); S2v.push_back(v); } };
        for (u64 w : L1v) {
            u64 v;
            if (applyop('+', w, w, lim, v)) addS2(v, {w, w, '+'});
            if (applyop('*', w, w, lim, v)) addS2(v, {w, w, '*'});
            for (u64 x : P) {
                if (applyop('+', x, w, lim, v)) addS2(v, {x, w, '+'});
                if (applyop('*', x, w, lim, v)) addS2(v, {x, w, '*'});
                if (applyop('-', x, w, lim, v)) addS2(v, {x, w, '-'});
                if (applyop('-', w, x, lim, v)) addS2(v, {w, x, '-'});
                if (applyop('/', x, w, lim, v)) addS2(v, {x, w, '/'});
                if (applyop('/', w, x, lim, v)) addS2(v, {w, x, '/'});
            }
        }
    }

    // level of v: 0 pool, 1 L1, 2 S2, else -1
    int level(u64 v) { if (Ph.find(v) >= 0) return 0; if (L1h.find(v) >= 0) return 1; if (S2h.find(v) >= 0) return 2; return -1; }
    // append plan producing v (v must have level 0..2)
    void expand(u64 v, vector<Rec>& out) {
        if (Ph.find(v) >= 0) return;
        long long k = L1h.find(v);
        if (k >= 0) { out.push_back(L1r[k]); return; }
        k = S2h.find(v);
        Rec r = S2r[k];
        expand(r.x, out); if (r.y != r.x) expand(r.y, out);
        out.push_back(r);
    }
    static int plancost(const vector<Rec>& pl) {  // count distinct results
        set<tuple<u64, u64, char>> s; for (auto& r : pl) s.insert({r.x, r.y, r.op}); return s.size();
    }

    // check "u = L1 op L1" (cost 3). Returns true and fills plan.
    bool l1pair(u64 u, vector<Rec>& out) {
        Inv iv[6];
        for (u64 v : L1v) {
            int n = inverses(u, v, lim, iv);
            for (int i = 0; i < n; i++) if (L1h.find(iv[i].b) >= 0) {
                expand(v, out); expand(iv[i].b, out); out.push_back(mkrec(iv[i], v)); return true;
            }
        }
        return false;
    }
    bool pS2(u64 u, vector<Rec>& out) {  // u = P op S2 (cost 3)
        Inv iv[6];
        for (u64 p : P) {
            int n = inverses(u, p, lim, iv);
            for (int i = 0; i < n; i++) if (S2h.find(iv[i].b) >= 0) { expand(iv[i].b, out); out.push_back(mkrec(iv[i], p)); return true; }
        }
        return false;
    }

    // exact search: returns cost (<= maxc) and plan, or -1
    int exact(u64 t, int maxc, vector<Rec>& plan) {
        rebuild(); plan.clear();
        int lv = level(t);
        if (lv >= 0) { expand(t, plan); return lv; }
        if (maxc < 3) return -1;
        Inv iv[6], iv2[6];
        if (l1pair(t, plan)) return 3;
        plan.clear();
        if (pS2(t, plan)) return 3;
        plan.clear();
        if (maxc < 4) return -1;
        // L1 op S2
        for (u64 v : L1v) {
            int n = inverses(t, v, lim, iv);
            for (int i = 0; i < n; i++) if (S2h.find(iv[i].b) >= 0) {
                expand(v, plan); expand(iv[i].b, plan); plan.push_back(mkrec(iv[i], v)); return plancost(plan);
            }
        }
        // P op (L1 op L1)  and  P op (P op S2)
        for (u64 p : P) {
            int n = inverses(t, p, lim, iv);
            for (int i = 0; i < n; i++) {
                u64 u = iv[i].b;
                if (u > lim) continue;
                plan.clear();
                if (pS2(u, plan) || l1pair(u, plan)) { plan.push_back(mkrec(iv[i], p)); return plancost(plan); }
            }
        }
        plan.clear();
        if (maxc < 5) return -1;
        // S2 op S2
        for (size_t k = 0; k < S2v.size(); k++) {
            u64 v = S2v[k];
            int n = inverses(t, v, lim, iv);
            for (int i = 0; i < n; i++) if (S2h.find(iv[i].b) >= 0) {
                expand(v, plan); expand(iv[i].b, plan); plan.push_back(mkrec(iv[i], v)); return plancost(plan);
            }
        }
        (void)iv2;
        return -1;
    }

    double est(u64 x) {
        int lv = level(x);
        if (lv >= 0) return lv;
        double b = log2((double)x);
        return 3.0 + max(0.0, b - prm.B0) / prm.K;
    }

    // build t into a register
    void build(u64 t, int depth) {
        rebuild();
        if (Ph.find(t) >= 0) return;
        vector<Rec> plan;
        int c = exact(t, depth == 0 ? prm.maxexact : min(prm.maxexact, 4), plan);
        if (c >= 0) { run(plan); return; }
        if (depth > 40) { binary(t); return; }
        // candidate sets
        struct C { u64 v; int c; };
        vector<C> U;  // pool + L1, sorted
        for (u64 p : P) U.push_back({p, 0});
        for (u64 v : L1v) U.push_back({v, 1});
        sort(U.begin(), U.end(), [](const C& a, const C& b) { return a.v < b.v; });
        double best = 1e18; int kind = -1; u64 bA = 0, bB = 0;
        auto consider = [&](double sc, int k, u64 A, u64 B) {
            if (prm.noise > 0) sc += prm.noise * uniform_real_distribution<double>(0, 1)(rng);
            if (sc < best) { best = sc; kind = k; bA = A; bB = B; }
        };
        auto tryA = [&](u64 A, int ca) {
            if (A < 2) return;
            // additive
            u64 R = A > t ? A - t : t - A;
            if (R < t && R) { int lr = level(R); if (lr >= 0) consider(ca + 1 + lr, 0, A, 0); }
            u64 q = t / A;
            auto it = lower_bound(U.begin(), U.end(), q, [](const C& c, u64 v) { return c.v < v; });
            for (int o = -1; o <= 0; o++) {
                auto jt = it + o;
                if (jt < U.begin() || jt >= U.end()) continue;
                u64 B = jt->v; if (B < 2) continue;
                i128 pr = (i128)A * B; if (pr > lim) continue;
                u64 pp = (u64)pr; u64 R2 = pp > t ? pp - t : t - pp;
                if (R2 >= t) continue;
                consider(ca + jt->c + 1 + (R2 ? 1 + est(R2) : 0), 1, A, B);
            }
        };
        for (u64 p : P) tryA(p, 0);
        for (u64 v : L1v) tryA(v, 1);
        for (u64 v : S2v) tryA(v, 2);
        // Horner: t = Q*B + R, Q built recursively
        for (auto& cb : U) {
            u64 B = cb.v; if (B < 2 || B >= t) continue;
            u64 Q = t / B, R = t - Q * B;
            if (Q < 2) continue;
            consider(cb.c + est(Q) + 1 + (R ? 1 + est(R) : 0), 2, Q, B);
        }
        if (kind < 0) { binary(t); return; }
        if (kind == 0) {
            build(bA, depth + 1); hold(bA);
            u64 R = bA > t ? bA - t : t - bA;
            build(R, depth + 1);
            release(bA);
            if (Ph.find(t) < 0) { rebuild(); if (Ph.find(t) < 0) emit(bA > t ? Rec{bA, R, '-'} : Rec{bA, R, '+'}); }
            return;
        }
        // kind 1: A*B (+/-R); kind 2: Q*B + R
        u64 A = bA, B = bB;
        build(B, depth + 1); hold(B);
        build(A, depth + 1); hold(A);
        rebuild();
        if (Ph.find(B) < 0) build(B, depth + 1);
        u64 pp = A * B;
        emit({A, B, '*'});
        release(A); release(B);
        hold(pp);
        u64 R = pp > t ? pp - t : t - pp;
        if (R) {
            build(R, depth + 1);
            rebuild();
            if (Ph.find(t) < 0) emit(pp > t ? Rec{pp, R, '-'} : Rec{pp, R, '+'});
        }
        release(pp);
    }

    void binary(u64 t) {
        rebuild();
        if (Ph.find(t) >= 0) return;
        if (Ph.find(1) < 0) emit({P[0], P[0], '/'});
        hold(1);
        if (t > 1) {
            u64 h = t / 2;
            if (h > 1) binary(h);
            hold(h);
            if (h * 2 != h) { rebuild(); if (Ph.find(2 * h) < 0) emit({h, h, '+'}); }
            release(h);
            if (t & 1) emit({2 * h, 1, '+'});
        }
        release(1);
    }

    void solve() {
        vector<Rec> plan;
        while (!rem.empty()) {
            rebuild();
            // pass 1: anything of cost <= 3 (cheapest first)
            int bc = 99; vector<Rec> bp;
            for (u64 t : rem) {
                int c = exact(t, 3, plan);
                if (c >= 0 && c < bc) { bc = c; bp = plan; if (c <= 1) break; }
            }
            if (bc <= 3) { size_t n0 = prog.size(); run(bp); if (dbg) fprintf(stderr, "exact%d +%zu rem=%zu\n", bc, prog.size() - n0, rem.size()); continue; }
            // pass 2: cost 4, then 5 (first found, ascending target)
            bool done = false;
            for (int mc = 4; mc <= prm.maxexact && !done; mc++) {
                for (u64 t : rem) {
                    int c = exact(t, mc, plan);
                    if (c >= 0) { size_t n0 = prog.size(); run(plan); done = true; if (dbg) fprintf(stderr, "exact%d +%zu rem=%zu\n", c, prog.size() - n0, rem.size()); break; }
                }
            }
            if (done) continue;
            u64 t = *rem.begin();
            if (prm.noise > 0 && rem.size() > 1 && (rng() % 4 == 0)) { auto it = rem.begin(); ++it; t = *it; }
            size_t n0 = prog.size();
            build(t, 0);
            if (dbg) fprintf(stderr, "approx t=%llu bits=%.1f +%zu rem=%zu P=%zu L1=%zu S2=%zu\n", t, log2((double)t), prog.size() - n0, rem.size(), P.size(), L1v.size(), S2v.size());
        }
    }

    string json() const {
        string s = "[";
        for (size_t i = 0; i < prog.size(); i++) {
            if (i) s += ",";
            char buf[64]; snprintf(buf, sizeof buf, "[\"%c\",%d,%d,%d]", progop[i], prog[i][1], prog[i][2], prog[i][3]);
            s += buf;
        }
        return s + "]";
    }
};

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: solver in out [seed] [K] [B0] [maxexact] [noise]\n"); return 1; }
    Params prm;
    if (argc > 3) prm.seed = strtoull(argv[3], 0, 10);
    if (argc > 4) prm.K = atof(argv[4]);
    if (argc > 5) prm.B0 = atof(argv[5]);
    if (argc > 6) prm.maxexact = atoi(argv[6]);
    if (argc > 7) prm.noise = atof(argv[7]);
    ifstream in(argv[1]); ofstream out(argv[2]);
    int N; in >> N;
    for (int k = 0; k < N; k++) {
        string id; int ns, nt; u64 lim;
        in >> id >> ns; vector<u64> s(ns); for (auto& x : s) in >> x;
        in >> nt; vector<u64> t(nt); for (auto& x : t) in >> x;
        in >> lim;
        Machine m(s, t, lim, prm);
        m.solve();
        out << id << " " << m.json() << "\n"; out.flush();
    }
}
