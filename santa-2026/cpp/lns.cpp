// Value-set LNS ("cut & regrow") improver for existing programs.
//
// Build:  g++ -O2 -std=c++17 -o cpp/lns.exe cpp/lns.cpp
// Usage:  lns.exe in.txt out.txt seconds_per_puzzle seed
//   in.txt : N, then per puzzle one line: id ns s.. nt t.. limit L (op a b d)*L   (op: 0+ 1- 2* 3/)
//   out.txt: per improved puzzle: id <JSON program>
//
// A program is viewed as a SET of values, each with a recipe (op, x, y) over earlier values.
// Move: pick value X, cut X plus its private cone D (helpers used only inside D), regrow X from the rest
// (excluding X's descendants) with k new helpers. Accept if 1+k <= |D| (equal = plateau walk).
// Every accepted state must be schedulable in 48 registers.
#include <bits/stdc++.h>
using namespace std;
typedef unsigned long long u64;
typedef __int128 i128;
static const int NREG = 48;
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
        return plan;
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
        int maxNew = min<int>((int)D.size() - 1 + slack, 2);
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
                if (s.move(S, slack)) { acc++; if (S.rec.size() < best.rec.size()) best = S; }
            }
            if (S.rec.size() > best.rec.size() + 3) S = best;
        }
        if (getenv("LNS_DEBUG")) fprintf(stderr, "%s: L0=%zu set=%zu best=%zu moves=%ld acc=%ld\n", p.id.c_str(), L0, S.rec.size(), best.rec.size(), moves, acc);
        if (best.rec.size() < L0) {
            auto prog = s.emit(best);
            out << p.id << " [";
            for (size_t i = 0; i < prog.size(); i++) { if (i) out << ","; out << "[\"" << OPC[prog[i][0]] << "\"," << prog[i][1] << "," << prog[i][2] << "," << prog[i][3] << "]"; }
            out << "]\n"; out.flush();
            fprintf(stderr, "%s: %zu -> %zu (moves %ld, accepted %ld)\n", p.id.c_str(), L0, prog.size(), moves, acc);
        }
    }
}
