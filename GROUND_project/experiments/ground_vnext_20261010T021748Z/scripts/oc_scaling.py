"""Ontology-size scaling of GROUND-ONTO's symbolic side (CPU; efficiency table).
compile(T): leaves_T(Q) for every category Q by memoised closure over union / remove / add rules (nested category references allowed).
Correctness check: compile(o1), compile(o2) reproduce the stored compiled member lists exactly.
Scaling: synthetic user ontologies with N in {1e2, 1e3, 1e4, 1e5} categories, each a union of 2-4 existing symbols (leaves or earlier categories,
so depth grows with N), 10% with remove/add edits. Reported: compile wall time, mean |leaves|, and per-question decision time
(max over member evidence from one cached image record), median of 5 repetitions. Writes ontocontrol/SCALING.json."""
import json, random, time, statistics as st, sys
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/ontocontrol"
sys.setrecursionlimit(1_000_000)
def compile_onto(T, leaves):
    memo = {}
    def lv(sym):
        if sym in leaves: return frozenset([sym])
        if sym in memo: return memo[sym]
        acc = set()
        for r in T[sym]["rules"]:
            if r["type"] == "union":
                for s in r["of"]: acc |= lv(s)
            elif r["type"] == "remove": acc -= set().union(*(lv(s) for s in r["of"]))
            elif r["type"] == "add":
                for s in r["of"]: acc |= lv(s)
        memo[sym] = frozenset(acc); return memo[sym]
    return {q: lv(q) for q in T}
rec = json.loads(open(O + "/leafscores_fast_gx23_s0.jsonl").readline()); LEAVES = sorted(rec["m"])
A, B, Cc = 0.7005, 0.8221, 1.1399; ev = {c: A * rec["m"][c] + B * (rec["e_hat"].get(c) or 0.0) + Cc for c in LEAVES}
out = {"correctness": {}, "scaling": []}
for sfx in ("", "_o2"):
    U = json.load(open(O + f"/user_ontology{sfx}.json")); C = compile_onto(U, set(LEAVES))
    out["correctness"]["o1" if not sfx else "o2"] = all(sorted(C[q]) == sorted(U[q]["members"]) for q in U)
print("correctness:", out["correctness"])
for N in (100, 1000, 10000, 100000):
    rng = random.Random(N); syms = list(LEAVES); T = {}
    for i in range(N):
        name = f"q{i}"; of = rng.sample(syms, rng.randint(2, 4)); rules = [{"type": "union", "of": of}]
        if rng.random() < 0.1: rules += [{"type": "remove", "of": [rng.choice(LEAVES)]}, {"type": "add", "of": [rng.choice(LEAVES)]}]
        T[name] = {"rules": rules}; syms.append(name)
    ct, dt = [], []
    for _ in range(5):
        t0 = time.perf_counter(); C = compile_onto(T, set(LEAVES)); ct.append(time.perf_counter() - t0)
        qs = [f"q{rng.randrange(N)}" for _ in range(10000)]
        t0 = time.perf_counter(); _ = [max((ev[c] for c in C[q]), default=-99.0) for q in qs]; dt.append((time.perf_counter() - t0) / len(qs))
    row = {"n_categories": N, "compile_s": round(st.median(ct), 4), "mean_leaves": round(st.mean(len(v) for v in C.values()), 1),
           "decision_us_per_question": round(1e6 * st.median(dt), 2)}
    out["scaling"].append(row); print(row, flush=True)
json.dump(out, open(O + "/SCALING.json", "w"), indent=1)
