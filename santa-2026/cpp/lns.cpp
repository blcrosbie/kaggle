// Value-set LNS ("cut & regrow") improver for existing programs.
//
// Build:  automatic: src/osenv.py compiles to cpp/build/lns[.exe] when missing/stale
//         (by hand: g++ -O2 -std=c++17 -o cpp/build/lns cpp/lns.cpp; add .exe -static on Windows/MinGW)
// Usage:  lns in.txt out.txt seconds_per_puzzle seed
//   in.txt : N, then per puzzle one line: id ns s.. nt t.. limit L (op a b d)*L   (op: 0+ 1- 2* 3/)
//   out.txt: per improved puzzle: id <JSON program>
//
// A program is viewed as a SET of values, each with a recipe (op, x, y) over earlier values.
// Move: pick value X, cut X plus its private cone D (helpers used only inside D), regrow X from the rest
// (excluding X's descendants) with k new helpers. Accept if 1+k <= |D| (equal = plateau walk).
// Every accepted state must be schedulable in 48 registers.
// LNS_JOINT=p: share of moves that are joint moves (one new helper rebuilds every value it makes cheaper).
#include <bits/stdc++.h>
using namespace std;
typedef unsigned long long u64;
typedef __int128 i128;
static const int NREG = 48;
static const int JMAX = 1024;  // max values a joint move handles (bitset width)
static const char OPC[4] = {'+', '-', '*', '/'};

static inline u64 hmix(u64 k) { k ^= k >> 31; k *= 0x9E3779B97F4A7C15ULL; k ^= k >> 29; return k; }
struct Rec { u64 x, y; char op; };

struct HMap {  // u64 -> int, open addressing, epoch-cleared
    vector<u64> keys; vector<int> vals; vector<uint32_t> ep; uint32_t cur = 1; u64 mask = 0;
    void init(size_t cap) { size_t c = 16; while (c < cap * 2) c <<= 1; keys.assign(c, 0); vals.assign(c, 0); ep.assign(c, 0); mask = c - 1; }
    void clear() { if (++cur == 0) { std::fill(ep.begin(), ep.end(), 0); cur = 1; } }
    bool insert(u64 k, int v) {
        u64 i = hmix(k) & mask;
        while (ep[i] == cur) { if (keys[i] == k) return false; i = (i + 1) & mask; }
        ep[i] = cur; keys[i] = k; vals[i] = v; return true;
    }
    inline int find(u64 k) const {
        u64 i = hmix(k) & mask;
        while (ep[i] == cur) { if (keys[i] == k) return vals[i]; i = (i + 1) & mask; }
        return -1;
    }
};

static inline bool applyop(char op, u64 x, u64 y, u64 lim, u64& r) {
    switch (op) {
        case '+': if ((i128)x + y > lim) return false; r = x + y; return true;
        case '-': if (x <= y) return false; r = x - y; return true;
        case '*': if ((i128)x * y > lim) return false; r = x * y; return true;
        default: if (x % y) return false; r = x / y; return r > 0;
    }
}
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
static inline Rec mk(const Inv& v, u64 a) { return v.afirst ? Rec{a, v.b, v.op} : Rec{v.b, a, v.op}; }

struct Puzzle { string id; vector<u64> start, targets; u64 lim; vector<array<int, 4>> prog; };

struct State {
    // computed values -> recipe; order = schedule
    unordered_map<u64, Rec> rec;
    vector<u64> order;
};

struct Solver {
    Puzzle P; mt19937_64 rng;
    double deepP = getenv("LNS_DEEP") ? atof(getenv("LNS_DEEP")) : 0.0;  // share of moves allowed a 3-helper regrow
    long bigCones = 0;
    double elimP = getenv("LNS_ELIM") ? atof(getenv("LNS_ELIM")) : 0.0;  // share of moves that try shared-helper removal
    double jointP = getenv("LNS_JOINT") ? atof(getenv("LNS_JOINT")) : 0.0;  // share of moves that are joint (Hcub-style) moves
    unordered_set<u64> isStart, isTarget;
    HMap Rh, L1h; vector<Rec> L1r; vector<u64> L1v;

    Solver(const Puzzle& p, u64 seed) : P(p), rng(seed) {
        for (u64 s : P.start) isStart.insert(s);
        for (u64 t : P.targets) isTarget.insert(t);
        Rh.init(1024); L1h.init(1 << 17);
    }

    bool fromProgram(State& S) {
        u64 reg[NREG] = {0};
        for (size_t i = 0; i < P.start.size(); i++) reg[i] = P.start[i];
        for (auto& ins : P.prog) {
            u64 x = reg[ins[1]], y = reg[ins[2]], r;
            if (!x || !y || !applyop(OPC[ins[0]], x, y, P.lim, r)) return false;
            reg[ins[3]] = r;
            if (isStart.count(r) || S.rec.count(r)) continue;  // dedupe
            S.rec[r] = {x, y, OPC[ins[0]]};
            S.order.push_back(r);
        }
        prune(S);
        return true;
    }

    // remove helpers nobody uses (repeat until stable)
    void prune(State& S) {
        while (true) {
            unordered_map<u64, int> uses;
            for (auto& kv : S.rec) { uses[kv.second.x]++; if (kv.second.y != kv.second.x) uses[kv.second.y]++; }
            vector<u64> dead;
            for (auto& kv : S.rec) if (!isTarget.count(kv.first) && !uses.count(kv.first)) dead.push_back(kv.first);
            if (dead.empty()) return;
            for (u64 d : dead) S.rec.erase(d);
            S.order.erase(remove_if(S.order.begin(), S.order.end(), [&](u64 v) { return !S.rec.count(v); }), S.order.end());
        }
    }

    // ---------------------------------------------------------------- scheduling
    // peak registers for a given order (-1 if order invalid)
    int peak(const State& S, const vector<u64>& ord) {
        unordered_map<u64, int> remUse;
        for (u64 v : ord) { auto& r = S.rec.at(v); remUse[r.x]++; if (r.y != r.x) remUse[r.y]++; }
        unordered_set<u64> live;
        for (u64 s : P.start) if (remUse.count(s)) live.insert(s);
        int pk = live.size();
        for (u64 v : ord) {
            auto& r = S.rec.at(v);
            if (!live.count(r.x) || !live.count(r.y)) return -1;
            if (--remUse[r.x] == 0) live.erase(r.x);
            if (r.y != r.x && --remUse[r.y] == 0) live.erase(r.y);
            int now = live.size() + 1;
            pk = max(pk, now);
            if (remUse.count(v) && remUse[v] > 0) live.insert(v);
        }
        return pk;
    }

    // topological order close to priority (lower first); regAware picks nodes that free registers
    vector<u64> topo(const State& S, const unordered_map<u64, double>& pri, bool regAware) {
        unordered_map<u64, int> indeg; unordered_map<u64, vector<u64>> cons; unordered_map<u64, int> remUse;
        for (auto& kv : S.rec) {
            u64 v = kv.first; auto& r = kv.second; int d = 0;
            for (u64 o : {r.x, r.y}) { if (o == r.y && r.y == r.x && &o != &o) {} }
            if (S.rec.count(r.x)) { d++; cons[r.x].push_back(v); }
            if (r.y != r.x && S.rec.count(r.y)) { d++; cons[r.y].push_back(v); }
            indeg[v] = d;
            remUse[r.x]++; if (r.y != r.x) remUse[r.y]++;
        }
        vector<u64> ready, out;
        for (auto& kv : indeg) if (kv.second == 0) ready.push_back(kv.first);
        while (!ready.empty()) {
            size_t bi = 0; double bs = 1e300;
            for (size_t i = 0; i < ready.size(); i++) {
                u64 v = ready[i]; double s = pri.at(v);
                if (regAware) {
                    auto& r = S.rec.at(v);
                    int frees = (remUse[r.x] == 1) + (r.y != r.x && remUse[r.y] == 1);
                    int keeps = remUse.count(v) ? 1 : 0;
                    s += 1e6 * (keeps - frees);
                }
                if (s < bs) { bs = s; bi = i; }
            }
            u64 v = ready[bi]; ready[bi] = ready.back(); ready.pop_back();
            out.push_back(v);
            auto& r = S.rec.at(v);
            remUse[r.x]--; if (r.y != r.x) remUse[r.y]--;
            auto it = cons.find(v);
            if (it != cons.end()) for (u64 c : it->second) if (--indeg[c] == 0) ready.push_back(c);
        }
        if (out.size() != S.rec.size()) out.clear();
        return out;
    }

    bool schedule(State& S, const unordered_map<u64, double>& pri) {
        vector<u64> o = topo(S, pri, false);
        if (!o.empty()) { int pk = peak(S, o); if (pk >= 0 && pk <= NREG) { S.order = o; return true; } }
        o = topo(S, pri, true);
        if (!o.empty()) { int pk = peak(S, o); if (pk >= 0 && pk <= NREG) { S.order = o; return true; } }
        return false;
    }

    vector<array<int, 4>> emit(const State& S) {
        unordered_map<u64, int> remUse;
        for (u64 v : S.order) { auto& r = S.rec.at(v); remUse[r.x]++; if (r.y != r.x) remUse[r.y]++; }
        int reg[NREG]; u64 val[NREG];
        for (int i = 0; i < NREG; i++) { reg[i] = 0; val[i] = 0; }
        unordered_map<u64, int> where;
        for (size_t i = 0; i < P.start.size(); i++) { val[i] = P.start[i]; if (remUse.count(P.start[i]) && !where.count(P.start[i])) where[P.start[i]] = i; }
        vector<char> busy(NREG, 0);
        for (auto& kv : where) busy[kv.second] = 1;
        vector<array<int, 4>> prog;
        for (u64 v : S.order) {
            auto& r = S.rec.at(v);
            int a = where.at(r.x), b = where.at(r.y);
            if (--remUse[r.x] == 0) { busy[a] = 0; where.erase(r.x); }
            if (r.y != r.x && --remUse[r.y] == 0) { busy[b] = 0; where.erase(r.y); }
            int d = -1;
            for (int i = 0; i < NREG; i++) if (!busy[i]) { d = i; break; }
            if (d < 0) { fprintf(stderr, "emit: out of registers\n"); exit(5); }
            int opi = r.op == '+' ? 0 : r.op == '-' ? 1 : r.op == '*' ? 2 : 3;
            prog.push_back({opi, a, b, d});
            if (remUse.count(v) && remUse[v] > 0) { busy[d] = 1; where[v] = d; }
        }
        return prog;
    }

    // ---------------------------------------------------------------- regrow search
    // find recipe for t from values R with at most maxNew new helpers. Returns plan (helpers..., t) or empty.
    vector<Rec> regrow(u64 t, const vector<u64>& R, int maxNew, const Rec* avoid) {
        Inv iv[6];
        vector<Rec> plan;
        u64 lim = P.lim;
        Rh.clear();
        for (size_t i = 0; i < R.size(); i++) Rh.insert(R[i], i);
        size_t n = R.size(); size_t off = rng() % max<size_t>(n, 1);
        // k = 0
        for (size_t ii = 0; ii < n; ii++) {
            u64 a = R[(ii + off) % n];
            int m = inverses(t, a, lim, iv);
            for (int i = 0; i < m; i++) if (Rh.find(iv[i].b) >= 0) {
                Rec r = mk(iv[i], a);
                if (avoid && ((r.x == avoid->x && r.y == avoid->y) || (r.x == avoid->y && r.y == avoid->x)) && r.op == avoid->op) continue;
                plan.push_back(r); return plan;
            }
        }
        if (maxNew < 1) return plan;
        // L1
        L1h.clear(); L1r.clear(); L1v.clear();
        auto add = [&](u64 v, Rec r) { if (Rh.find(v) >= 0 || v == t) return; if (L1h.insert(v, L1r.size())) { L1r.push_back(r); L1v.push_back(v); } };
        for (size_t i = 0; i < n; i++) for (size_t j = i; j < n; j++) {
            u64 x = R[i], y = R[j], v;
            if (applyop('+', x, y, lim, v)) add(v, {x, y, '+'});
            if (applyop('*', x, y, lim, v)) add(v, {x, y, '*'});
            u64 hi = max(x, y), lo = min(x, y);
            if (applyop('-', hi, lo, lim, v)) add(v, {hi, lo, '-'});
            if (applyop('/', hi, lo, lim, v)) add(v, {hi, lo, '/'});
        }
        // k = 1: t = a op y
        for (size_t ii = 0; ii < n; ii++) {
            u64 a = R[(ii + off) % n];
            int m = inverses(t, a, lim, iv);
            for (int i = 0; i < m; i++) { int k = L1h.find(iv[i].b); if (k >= 0) { plan.push_back(L1r[k]); plan.push_back(mk(iv[i], a)); return plan; } }
        }
        for (u64 y : L1v) {
            u64 v;
            if (applyop('+', y, y, lim, v) && v == t) { plan.push_back(L1r[L1h.find(y)]); plan.push_back({y, y, '+'}); return plan; }
            if (applyop('*', y, y, lim, v) && v == t) { plan.push_back(L1r[L1h.find(y)]); plan.push_back({y, y, '*'}); return plan; }
        }
        if (maxNew < 2) return plan;
        // k = 2: t = y op z (y, z in L1), random start
        size_t m1 = L1v.size(); size_t o1 = m1 ? rng() % m1 : 0;
        for (size_t ii = 0; ii < m1; ii++) {
            u64 y = L1v[(ii + o1) % m1];
            int m = inverses(t, y, lim, iv);
            for (int i = 0; i < m; i++) { int k = L1h.find(iv[i].b); if (k >= 0) {
                plan.push_back(L1r[L1h.find(y)]); if (iv[i].b != y) plan.push_back(L1r[k]); plan.push_back(mk(iv[i], y)); return plan; } }
        }
        // k = 2: t = a op w, w = b op y   (sample up to 48 anchors a: full scan is |R|^2 * 36 lookups)
        size_t na = min<size_t>(n, 48);
        for (size_t ii = 0; ii < na; ii++) {
            u64 a = R[(n > 48) ? rng() % n : (ii + off) % n];
            int m = inverses(t, a, lim, iv);
            for (int i = 0; i < m; i++) {
                u64 w = iv[i].b; if (w > lim || Rh.find(w) >= 0) continue;
                Inv iv2[6];
                for (size_t jj = 0; jj < n; jj++) {
                    u64 b = R[jj];
                    int m2 = inverses(w, b, lim, iv2);
                    for (int j = 0; j < m2; j++) { int k = L1h.find(iv2[j].b); if (k >= 0 && iv2[j].b != w) {
                        plan.push_back(L1r[k]); plan.push_back(mk(iv2[j], b)); plan.push_back(mk(iv[i], a)); return plan; } }
                }
            }
        }
        if (maxNew < 3) return plan;
        deepCalls++;
        plan = deep3(t, R);
        if (!plan.empty()) deepFound++;
        return plan;
    }

    // ---------------------------------------------------------------- 3-helper regrow (meet in the middle)
    // R = reusable values, L1 = one-step values over R (built above). Shapes searched, with t the value to rebuild:
    //   A: t = y' o w,        w = c o y          (y, y' in L1, c in R)       helpers y, y', w
    //   B: t = a o w,         w = y o z          (a in R, y, z in L1)        helpers y, z, w
    //   C: t = a o w,  w = b o u,  u = c o y     (a, b, c in R, y in L1)     helpers y, u, w
    // A and C share one enumeration of v = c o y: look v up in WA (w-values that finish t with some y')
    // and in UC (u-values two R-steps below t). B scans L1 against a few w-values one R-step below t.
    // Anchors are sampled (DEEP_* below) so one call stays well under a second.
    long deepCalls = 0, deepFound = 0;
    HMap WAh, UCh; vector<pair<int, Inv>> WAr; vector<array<u64, 2>> UCab; vector<array<Inv, 2>> UCiv;

    bool fresh(u64 v, u64 t) { return v != t && v <= P.lim && v > 0 && Rh.find(v) < 0; }

    // every helper new, distinct, not t; last step makes t
    bool planOK(const vector<Rec>& pl, u64 t) {
        unordered_set<u64> seen; u64 v = 0;
        for (size_t i = 0; i < pl.size(); i++) {
            if (!applyop(pl[i].op, pl[i].x, pl[i].y, P.lim, v)) return false;
            if (i + 1 < pl.size() && (!fresh(v, t) || !seen.insert(v).second)) return false;
        }
        return v == t;
    }

    vector<Rec> deep3(u64 t, const vector<u64>& R) {
        const size_t DEEP_C = 24, DEEP_A = 32, DEEP_B = 6;
        u64 lim = P.lim; size_t n = R.size(), m1 = L1v.size();
        vector<Rec> plan;
        if (!n || !m1) return plan;
        Inv iv[6], iv2[6];
        // WA: w -> (y', inverse) with t = y' o w
        if (!WAh.mask) { WAh.init(1 << 20); UCh.init(1 << 19); }
        WAh.clear(); WAr.clear();
        for (size_t i = 0; i < m1 && WAr.size() < (1u << 19); i++) {
            int m = inverses(t, L1v[i], lim, iv);
            for (int k = 0; k < m; k++) if (fresh(iv[k].b, t) && WAh.insert(iv[k].b, WAr.size())) WAr.push_back({(int)i, iv[k]});
        }
        // UC: u -> (a, b, inverses) with t = a o (b o u), sampled anchors a
        UCh.clear(); UCab.clear(); UCiv.clear();
        vector<u64> ws; vector<pair<u64, Inv>> wsrc;
        for (size_t s = 0; s < min(n, DEEP_A); s++) {
            u64 a = R[n > DEEP_A ? rng() % n : s];
            int m = inverses(t, a, lim, iv);
            for (int k = 0; k < m; k++) {
                u64 w = iv[k].b; if (!fresh(w, t)) continue;
                wsrc.push_back({a, iv[k]});
                for (size_t j = 0; j < n && UCab.size() < (1u << 18); j++) {
                    u64 b = R[j]; int m2 = inverses(w, b, lim, iv2);
                    for (int q = 0; q < m2; q++) if (fresh(iv2[q].b, t) && UCh.insert(iv2[q].b, UCab.size())) { UCab.push_back({a, b}); UCiv.push_back({iv[k], iv2[q]}); }
                }
            }
        }
        // A + C: enumerate v = c o y
        auto tryV = [&](u64 v, Rec rv, int yi) -> bool {
            if (!fresh(v, t) || L1h.find(v) >= 0) return false;
            int k = WAh.find(v);
            if (k >= 0) {
                auto& e = WAr[k]; u64 y2 = L1v[e.first];
                vector<Rec> pl = {L1r[yi]};
                if (y2 != L1v[yi]) pl.push_back(L1r[e.first]);
                pl.push_back(rv); pl.push_back(mk(e.second, y2));
                if (planOK(pl, t)) { plan = pl; return true; }
            }
            k = UCh.find(v);
            if (k >= 0) {
                vector<Rec> pl = {L1r[yi], rv, mk(UCiv[k][1], UCab[k][1]), mk(UCiv[k][0], UCab[k][0])};
                if (planOK(pl, t)) { plan = pl; return true; }
            }
            return false;
        };
        for (size_t s = 0; s < min(n, DEEP_C); s++) {
            u64 c = R[n > DEEP_C ? rng() % n : s];
            for (size_t i = 0; i < m1; i++) {
                u64 y = L1v[i], v;
                if (applyop('+', c, y, lim, v) && tryV(v, {c, y, '+'}, i)) return plan;
                if (applyop('*', c, y, lim, v) && tryV(v, {c, y, '*'}, i)) return plan;
                if (applyop('-', c, y, lim, v) && tryV(v, {c, y, '-'}, i)) return plan;
                if (applyop('-', y, c, lim, v) && tryV(v, {y, c, '-'}, i)) return plan;
                if (applyop('/', c, y, lim, v) && tryV(v, {c, y, '/'}, i)) return plan;
                if (applyop('/', y, c, lim, v) && tryV(v, {y, c, '/'}, i)) return plan;
            }
        }
        // B: w one R-step below t, w = y o z over L1
        shuffle(wsrc.begin(), wsrc.end(), rng);
        for (size_t s = 0; s < min(wsrc.size(), DEEP_B); s++) {
            u64 a = wsrc[s].first, w = wsrc[s].second.b;
            for (size_t i = 0; i < m1; i++) {
                int m = inverses(w, L1v[i], lim, iv);
                for (int k = 0; k < m; k++) { int z = L1h.find(iv[k].b); if (z < 0) continue;
                    vector<Rec> pl = {L1r[i]};
                    if (L1v[z] != L1v[i]) pl.push_back(L1r[z]);
                    pl.push_back(mk(iv[k], L1v[i])); pl.push_back(mk(wsrc[s].second, a));
                    if (planOK(pl, t)) return pl;
                }
            }
        }
        return plan;
    }

    // ---------------------------------------------------------------- shared-helper removal
    // Pick a non-target helper h used by several values (consumers). Rebuild every consumer without h, from values
    // that neither depend on it nor are part of h's private cone; then h (and that cone) is dead and pruned.
    // Pass 1 tries a recipe over existing values for each consumer (no new helpers, microseconds); consumers
    // that fail get a share of the budget |cone(h)| + slack. Net change is measured exactly after pruning.
    long elimTry = 0, elimAcc = 0, elimGain = 0;

    static void buildCons(const State& S, unordered_map<u64, vector<u64>>& cons) {
        for (auto& kv : S.rec) { cons[kv.second.x].push_back(kv.first); if (kv.second.y != kv.second.x) cons[kv.second.y].push_back(kv.first); }
    }
    unordered_set<u64> privCone(const State& S, unordered_map<u64, vector<u64>>& cons, u64 X) {
        unordered_set<u64> D = {X};
        for (bool grow = true; grow;) {
            grow = false;
            for (auto& kv : S.rec) {
                u64 v = kv.first;
                if (D.count(v) || isTarget.count(v)) continue;
                auto& cs = cons[v];
                if (cs.empty()) continue;
                bool all = true; for (u64 c : cs) if (!D.count(c)) { all = false; break; }
                if (all) { D.insert(v); grow = true; }
            }
        }
        return D;
    }
    static unordered_set<u64> descendants(unordered_map<u64, vector<u64>>& cons, u64 X) {
        unordered_set<u64> desc; vector<u64> st = {X};
        while (!st.empty()) { u64 v = st.back(); st.pop_back(); for (u64 c : cons[v]) if (!desc.count(c)) { desc.insert(c); st.push_back(c); } }
        return desc;
    }

    bool elim(State& S, int slack) {
        vector<u64> hs;
        for (auto& kv : S.rec) if (!isTarget.count(kv.first)) hs.push_back(kv.first);
        if (hs.empty()) return false;
        u64 h = hs[rng() % hs.size()];
        unordered_map<u64, vector<u64>> cons; buildCons(S, cons);
        vector<u64> C = cons[h];
        if (C.empty()) return false;
        unordered_set<u64> Ph = privCone(S, cons, h);
        int budget = (int)Ph.size() + slack;
        elimTry++;
        shuffle(C.begin(), C.end(), rng);
        State N = S;
        unordered_map<u64, double> pri;
        for (size_t i = 0; i < S.order.size(); i++) pri[S.order[i]] = i;
        auto reusable = [&](u64 c) {
            unordered_set<u64> desc = descendants(cons, c);
            vector<u64> R;
            for (u64 s : P.start) R.push_back(s);
            for (auto& kv : S.rec) { u64 v = kv.first; if (v != c && !Ph.count(v) && !desc.count(v)) R.push_back(v); }
            return R;
        };
        vector<pair<u64, vector<u64>>> fails;
        for (u64 c : C) {
            vector<u64> R = reusable(c);
            vector<Rec> plan = regrow(c, R, 0, nullptr);
            if (plan.empty()) { fails.push_back({c, std::move(R)}); continue; }
            N.rec[c] = plan[0];
        }
        int used = 0;
        for (auto& f : fails) {
            int room = min(budget - used, 2);
            if (room < 1) return false;
            vector<Rec> plan = regrow(f.first, f.second, room, nullptr);
            if (plan.empty()) return false;
            for (size_t i = 0; i < plan.size(); i++) {
                u64 v; applyop(plan[i].op, plan[i].x, plan[i].y, P.lim, v);
                N.rec[v] = plan[i];
                if (v != f.first) pri[v] = pri[f.first] - 0.5 + 0.01 * i;
            }
            used += (int)plan.size() - 1;
        }
        prune(N);
        if (N.rec.count(h) || N.rec.size() > S.rec.size() + slack) return false;
        if (!schedule(N, pri)) return false;
        elimAcc++;
        if (N.rec.size() < S.rec.size()) elimGain++;
        S = std::move(N);
        return true;
    }

    // ---------------------------------------------------------------- joint move (Hcub-style)
    // Score EVERY candidate helper h one instruction away from the current values by how much it saves across
    // ALL values at once: a value v whose private cone costs c_v can be rebuilt as "h op a" (a existing, not a
    // descendant of v) for 1 instruction, saving c_v - 1. benefit(h) = sum over rescued v of (c_v - 1), minus 1
    // for h itself. Pick the best h, rebuild every value it rescues, prune, and keep it if it schedules in 48
    // registers. A single-cone LNS only finds such a helper by a lucky plateau step; this ranks them all.
    // Cone sizes use the single-consumer forest (an underestimate); the real change is measured after pruning.
    long jTry = 0, jAcc = 0, jGain = 0, jPos = 0, jFree = 0, jFailSize = 0, jFailSched = 0, jMiss = 0, jCycle = 0, jPeakSum = 0;
    HMap J1h; vector<Rec> J1r; vector<int> J1a, J1b;
    struct JUse { int v, a; Rec r; };      // rescued value v := h op vals[a]
    struct JCand { u64 h; int score; int lastv; vector<JUse> uses; };

    bool joint(State& S, int slack) {
        jTry++;
        vector<u64> vals; unordered_map<u64, int> idx;
        for (u64 s : P.start) if (!idx.count(s)) { idx[s] = vals.size(); vals.push_back(s); }
        for (u64 v : S.order) if (!idx.count(v)) { idx[v] = vals.size(); vals.push_back(v); }
        int n = vals.size();
        if (n > JMAX) return false;
        vector<vector<int>> cons(n);
        vector<char> hasRec(n, 0);
        for (u64 v : S.order) {
            auto& r = S.rec.at(v); int i = idx[v]; hasRec[i] = 1;
            cons[idx[r.x]].push_back(i); if (r.y != r.x) cons[idx[r.y]].push_back(i);
        }
        // descendants (S.order is topological), cone sizes + members via the single-consumer forest
        vector<bitset<JMAX>> desc(n), coneB(n);
        vector<int> cone(n, 1);
        for (int k = (int)S.order.size() - 1; k >= 0; k--) { int i = idx[S.order[k]]; for (int c : cons[i]) { desc[i].set(c); desc[i] |= desc[c]; } }
        for (int i = 0; i < n; i++) coneB[i].set(i);
        for (u64 v : S.order) {  // children before parents
            int i = idx[v];
            auto& r = S.rec.at(v);
            for (u64 o : {r.x, r.y}) {
                int u = idx[o];
                if (hasRec[u] && !isTarget.count(o) && cons[u].size() == 1 && cons[u][0] == i && !coneB[i][u]) { cone[i] += cone[u]; coneB[i] |= coneB[u]; }
            }
        }
        // L1: values one instruction away (not already present)
        if (!J1h.mask) J1h.init(1 << 19);
        J1h.clear(); J1r.clear(); J1a.clear(); J1b.clear();
        auto addL1 = [&](u64 v, int a, int b, char op, u64 x, u64 y) {
            if (idx.count(v)) return;
            if (J1h.insert(v, J1r.size())) { J1r.push_back({x, y, op}); J1a.push_back(a); J1b.push_back(b); }
        };
        for (int i = 0; i < n; i++) for (int j = i; j < n; j++) {
            u64 x = vals[i], y = vals[j], v;
            if (applyop('+', x, y, P.lim, v)) addL1(v, i, j, '+', x, y);
            if (applyop('*', x, y, P.lim, v)) addL1(v, i, j, '*', x, y);
            int hi = x >= y ? i : j, lo = x >= y ? j : i;
            if (applyop('-', vals[hi], vals[lo], P.lim, v)) addL1(v, hi, lo, '-', vals[hi], vals[lo]);
            if (applyop('/', vals[hi], vals[lo], P.lim, v)) addL1(v, hi, lo, '/', vals[hi], vals[lo]);
        }
        // score candidates
        vector<JCand> C; unordered_map<u64, int> cidx;
        Inv iv[6];
        vector<pair<int, Rec>> freeFix;  // v rebuildable from existing values alone
        for (int i = 0; i < n; i++) {
            if (!hasRec[i] || cone[i] < 2) continue;
            u64 v = vals[i];
            bool freeDone = false;
            for (int j = 0; j < n; j++) {
                if (j == i || desc[i][j] || coneB[i][j]) continue;
                int m = inverses(v, vals[j], P.lim, iv);
                for (int q = 0; q < m; q++) {
                    u64 b = iv[q].b;
                    auto e = idx.find(b);
                    if (e != idx.end()) {
                        int bi = e->second;
                        if (!freeDone && bi != i && !desc[i][bi] && !coneB[i][bi]) { freeFix.push_back({i, mk(iv[q], vals[j])}); freeDone = true; }
                        continue;
                    }
                    int k = J1h.find(b);
                    if (k < 0) continue;
                    int xa = J1a[k], xb = J1b[k];
                    if (xa == i || xb == i || desc[i][xa] || desc[i][xb] || coneB[i][xa] || coneB[i][xb]) continue;
                    auto it = cidx.find(b);
                    if (it == cidx.end()) { it = cidx.emplace(b, (int)C.size()).first; C.push_back({b, -1, -1, {}}); }
                    JCand& c = C[it->second];
                    if (c.lastv == i) continue;
                    c.lastv = i; c.score += cone[i] - 1; c.uses.push_back({i, j, mk(iv[q], vals[j])});
                }
            }
        }
        unordered_map<u64, double> pri;
        for (size_t i = 0; i < S.order.size(); i++) pri[S.order[i]] = i;
        State N = S; int expect = 0;
        if (!freeFix.empty()) {  // pure gains first
            auto& f = freeFix[rng() % freeFix.size()];
            N.rec[vals[f.first]] = f.second;
            jFree++;
        } else {
            if (C.empty()) return false;
            // rescues of one helper must not feed each other: for kept v, w require a_w not in {v} U desc(v)
            for (auto& c : C) {
                if (c.uses.size() < 2) continue;
                sort(c.uses.begin(), c.uses.end(), [&](const JUse& x, const JUse& y) { return cone[x.v] > cone[y.v]; });
                vector<JUse> keep; int sc = -1;
                for (auto& u : c.uses) {
                    bool ok = true;
                    for (auto& w : keep)
                        if (u.a == w.v || desc[w.v][u.a] || w.a == u.v || desc[u.v][w.a]      // would form a loop
                            || coneB[w.v][u.a] || coneB[u.v][w.a]                            // keeps the other's cone alive
                            || coneB[w.v][u.v] || coneB[u.v][w.v]) { ok = false; break; }    // nested cones: counted twice
                    if (ok) { keep.push_back(u); sc += cone[u.v] - 1; }
                }
                c.uses.swap(keep); c.score = sc;
            }
            int best = INT_MIN; for (auto& c : C) best = max(best, c.score);
            if (best < 0) return false;            // best > 0: improving; best == 0: plateau step
            vector<int> pick; for (int k = 0; k < (int)C.size(); k++) if (C[k].score == best) pick.push_back(k);
            JCand& c = C[pick[rng() % pick.size()]];
            if (c.score > 0) jPos++;
            expect = c.score;
            int k = J1h.find(c.h);
            N.rec[c.h] = J1r[k];
            double first = 1e300;
            for (auto& u : c.uses) { N.rec[vals[u.v]] = u.r; first = min(first, pri[vals[u.v]]); }
            pri[c.h] = first - 0.5;
        }
        size_t before = S.rec.size();
        prune(N);
        if (N.rec.size() > before + slack) { jFailSize++; return false; }
        if (!schedule(N, pri)) {
            jFailSched++;
            if (getenv("LNS_DEBUG")) { auto o = topo(N, pri, true); if (o.empty()) jCycle++; else jPeakSum += peak(N, o); }
            return false;
        }
        jAcc++;
        if ((int)before - (int)N.rec.size() < expect) jMiss++;
        if (N.rec.size() < before) jGain++;
        S = std::move(N);
        return true;
    }

    // one move; returns true if state changed (S updated in place)
    bool move(State& S, int slack = 0) {
        if (S.rec.empty()) return false;
        // pick X
        auto it = S.rec.begin(); std::advance(it, rng() % S.rec.size());
        u64 X = it->first;
        unordered_map<u64, vector<u64>> cons;
        for (auto& kv : S.rec) { cons[kv.second.x].push_back(kv.first); if (kv.second.y != kv.second.x) cons[kv.second.y].push_back(kv.first); }
        // private cone
        unordered_set<u64> D = {X};
        bool grow = true;
        while (grow) {
            grow = false;
            for (auto& kv : S.rec) {
                u64 v = kv.first;
                if (D.count(v) || isTarget.count(v)) continue;
                auto& cs = cons[v];
                if (cs.empty()) continue;
                bool all = true; for (u64 c : cs) if (!D.count(c)) { all = false; break; }
                if (all) { D.insert(v); grow = true; }
            }
        }
        // descendants of X
        unordered_set<u64> desc; vector<u64> st = {X};
        while (!st.empty()) { u64 v = st.back(); st.pop_back(); for (u64 c : cons[v]) if (!desc.count(c)) { desc.insert(c); st.push_back(c); } }
        vector<u64> R;
        for (u64 s : P.start) R.push_back(s);
        for (auto& kv : S.rec) if (!D.count(kv.first) && !desc.count(kv.first)) R.push_back(kv.first);
        // 3 helpers only when the cut cone pays for them, and only on a sampled share of moves (each costs ~0.1-1 s)
        int cap = (deepP > 0 && uniform_real_distribution<double>(0, 1)(rng) < deepP) ? 3 : 2;
        int maxNew = min<int>((int)D.size() - 1 + slack, cap);
        if (maxNew == 3) bigCones++;
        if (maxNew < 0) return false;
        Rec old = S.rec.at(X);
        vector<Rec> plan = regrow(X, R, maxNew, &old);
        if (plan.empty()) return false;
        // build new state
        State N = S;
        unordered_map<u64, double> pri;
        for (size_t i = 0; i < S.order.size(); i++) pri[S.order[i]] = i;
        double px = pri[X];
        for (u64 d : D) N.rec.erase(d);
        for (size_t i = 0; i < plan.size(); i++) {
            u64 v; applyop(plan[i].op, plan[i].x, plan[i].y, P.lim, v);
            N.rec[v] = plan[i];
            if (v != X) pri[v] = px - 0.5 + 0.01 * i;
        }
        prune(N);
        if (!schedule(N, pri)) return false;
        S = std::move(N);
        return true;
    }
};

static bool readPuzzle(istream& in, Puzzle& p) {
    int ns, nt, L;
    if (!(in >> p.id >> ns)) return false;
    p.start.resize(ns); for (auto& x : p.start) in >> x;
    in >> nt; p.targets.resize(nt); for (auto& x : p.targets) in >> x;
    in >> p.lim >> L; p.prog.resize(L);
    for (auto& ins : p.prog) in >> ins[0] >> ins[1] >> ins[2] >> ins[3];
    return true;
}

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: lns in out seconds seed\n"); return 1; }
    double secs = atof(argv[3]); u64 seed = strtoull(argv[4], 0, 10);
    ifstream in(argv[1]); ofstream out(argv[2]);
    int N; in >> N;
    for (int k = 0; k < N; k++) {
        Puzzle p; if (!readPuzzle(in, p)) break;
        Solver s(p, seed + k * 7919);
        State S;
        if (!s.fromProgram(S)) { fprintf(stderr, "%s: bad input program\n", p.id.c_str()); continue; }
        unordered_map<u64, double> pri; for (size_t i = 0; i < S.order.size(); i++) pri[S.order[i]] = i;
        if (!s.schedule(S, pri)) { fprintf(stderr, "%s: set view needs >48 regs, skipped\n", p.id.c_str()); continue; }
        State best = S; size_t L0 = p.prog.size();
        auto t0 = chrono::steady_clock::now();
        long moves = 0, acc = 0;
        // annealing: with probability pw a move may add one instruction; pw decays over the run.
        // If the walk drifts more than 3 above the best, restart from the best.
        double pw0 = getenv("LNS_PW") ? atof(getenv("LNS_PW")) : 0.02;
        double el = 0;
        while ((el = chrono::duration<double>(chrono::steady_clock::now() - t0).count()) < secs) {
            double pw = pw0 * pow(0.025, el / secs);
            for (int r = 0; r < 20; r++) {
                moves++;
                int slack = (uniform_real_distribution<double>(0, 1)(s.rng) < pw) ? 1 : 0;
                double u = uniform_real_distribution<double>(0, 1)(s.rng);
                bool ok = (u < s.jointP) ? s.joint(S, slack)
                        : (u < s.jointP + s.elimP) ? s.elim(S, slack) : s.move(S, slack);
                if (ok) { acc++; if (S.rec.size() < best.rec.size()) best = S; }
            }
            if (S.rec.size() > best.rec.size() + 3) S = best;
        }
        if (getenv("LNS_DEBUG")) fprintf(stderr, "%s: L0=%zu set=%zu best=%zu moves=%ld acc=%ld deep: cones=%ld calls=%ld found=%ld elim: try=%ld acc=%ld gain=%ld joint: try=%ld acc=%ld gain=%ld pos=%ld free=%ld failSize=%ld failSched=%ld miss=%ld cycle=%ld avgPeakOnFail=%.1f\n", p.id.c_str(), L0, S.rec.size(), best.rec.size(), moves, acc, s.bigCones, s.deepCalls, s.deepFound, s.elimTry, s.elimAcc, s.elimGain, s.jTry, s.jAcc, s.jGain, s.jPos, s.jFree, s.jFailSize, s.jFailSched, s.jMiss, s.jCycle, s.jPeakSum / max(1.0, (double)(s.jFailSched - s.jCycle)));
        if (best.rec.size() < L0) {
            auto prog = s.emit(best);
            out << p.id << " [";
            for (size_t i = 0; i < prog.size(); i++) { if (i) out << ","; out << "[\"" << OPC[prog[i][0]] << "\"," << prog[i][1] << "," << prog[i][2] << "," << prog[i][3] << "]"; }
            out << "]\n"; out.flush();
            fprintf(stderr, "%s: %zu -> %zu (moves %ld, accepted %ld)\n", p.id.c_str(), L0, prog.size(), moves, acc);
        }
    }
}
