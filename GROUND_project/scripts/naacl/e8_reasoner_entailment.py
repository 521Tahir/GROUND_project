"""E1(5.2)/E8 — independent reasoner check with HermiT (via owlready2, JDK 21 under $GROUND_CEPH/tools).
(1) Build an OWL ontology from the DEPLOYED T_train (geometry_v23_s0/tbox_train_pruned.json): named classes,
    SubClassOf, DisjointClasses (pairwise), SubClassOf(C, ObjectSomeValuesFrom(r, D)).
(2) Consistency + satisfiability of EVERY retained named concept (unsatisfiable classes after classification).
(3) T_new = held-out axioms NOT entailed by T_train, per type, with the reasoner (not the project's closure):
    sub:  C ⊑ D entailed  <=> D ∈ inferred ancestors(C)
    disj: C ⊓ D ⊑ ⊥ entailed <=> defined class X ≡ C ⊓ D is unsatisfiable
    role: C ⊑ ∃r.D entailed <=> defined class Y ≡ ∃r.D is an inferred ancestor of C
Errors/timeouts are recorded as UNRESOLVED (never as success). Also cross-checks the project's EL closure (E34).
Writes experiments/E8_reasoner_entailment/{metrics.json,metrics.csv,results.md}.
"""
import json, os, sys, time, csv, glob, traceback
from pathlib import Path
RUN_ROOT = Path(os.environ["RUN_ROOT"]); CODE = Path(os.environ["GROUND_ROOT"]); sys.path.insert(0, str(CODE))
from ground.ontology.store import TBox
import owlready2
jdk = sorted(glob.glob(os.environ["GROUND_CEPH"] + "/tools/jdk-21*/bin/java"))
assert jdk, "JDK not found"; owlready2.JAVA_EXE = jdk[0]; owlready2.JAVA_MEMORY = 48000
K = Path(os.environ["GROUND_CKPT"]); D = Path(os.environ["GROUND_DATA"]); OUT = RUN_ROOT / "experiments" / "E8_reasoner_entailment"; OUT.mkdir(parents=True, exist_ok=True)
tr = TBox.load(K / "geometry_v23_s0" / "tbox_train_pruned.json"); he = TBox.load(D / "ontology_v23c" / "tbox_held.json"); assert tr.concepts == he.concepts
N = len(tr.concepts); t0 = time.time(); log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.append(s)
onto = owlready2.get_ontology("http://ground.local/tbox_v23c_train#")
with onto:
    from owlready2 import Thing, ObjectProperty
    cls = [owlready2.types.new_class(f"C{i}", (Thing,)) for i in range(N)]
    for c, n in zip(cls, tr.concepts): c.label = [n]
    props = [owlready2.types.new_class(f"r_{r}", (ObjectProperty,)) for r in tr.roles]
    for h, t in tr.sub: cls[h].is_a.append(cls[t])
    for a, b in tr.disj: owlready2.AllDisjoint([cls[a], cls[b]])
    for c, r, d in tr.role_ax: cls[c].is_a.append(props[r].some(cls[d]))
    # held-axiom probes as DEFINED classes
    probes = {"disj": [], "role": []}
    for i, (a, b) in enumerate(he.disj):
        x = owlready2.types.new_class(f"XD{i}", (Thing,)); x.equivalent_to = [cls[a] & cls[b]]; probes["disj"].append((i, x))
    for i, (c, r, d) in enumerate(he.role_ax):
        y = owlready2.types.new_class(f"YR{i}", (Thing,)); y.equivalent_to = [props[r].some(cls[d])]; probes["role"].append((i, y))
say(f"built ontology: {N} classes, {len(tr.sub)} sub, {len(tr.disj)} disj, {len(tr.role_ax)} role, probes {len(probes['disj'])}+{len(probes['role'])} in {time.time()-t0:.0f}s")
status = {"reasoner": "HermiT (owlready2 %s)" % owlready2.VERSION, "java": jdk[0], "timeout_s": 10800, "outcome": "UNRESOLVED", "error": None}
t1 = time.time()
try:
    with onto:
        owlready2.sync_reasoner_hermit(onto, infer_property_values=False, debug=1)
    status["outcome"] = "COMPLETE"; status["reasoning_wall_s"] = time.time() - t1
except Exception as e:
    status["error"] = repr(e)[:2000]; status["reasoning_wall_s"] = time.time() - t1; say("REASONER FAILED:", status["error"]); traceback.print_exc()
res = {"status": status, "n_concepts": N}
if status["outcome"] == "COMPLETE":
    inconsistent = list(onto.world.inconsistent_classes()); unsat_named = sorted(int(c.name[1:]) for c in inconsistent if c.name.startswith("C") and c.name[1:].isdigit())
    res["unsatisfiable_named_concepts"] = {"n": len(unsat_named), "examples": [tr.concepts[i] for i in unsat_named[:30]]}
    unsat_set = {c.name for c in inconsistent}
    # sub entailment
    anc_cache = {}
    def anc(i):
        if i not in anc_cache: anc_cache[i] = {a.name for a in cls[i].ancestors()}
        return anc_cache[i]
    ent_sub = [(c, d) for c, d in he.sub if f"C{d}" in anc(c)]
    ent_disj = [i for i, x in probes["disj"] if x.name in unsat_set]
    ent_role = []
    for i, y in probes["role"]:
        c, r, d = he.role_ax[i]
        if y.name in anc(c): ent_role.append(i)
    # project closure (E34 definitions) for cross-check
    up = tr.sub_closure()
    def upr(c): return up.get(c, set()) | {c}
    part = {}
    for a, b in tr.disj: part.setdefault(a, set()).add(b); part.setdefault(b, set()).add(a)
    def disj_star(x, y): return any(part.get(a, set()) & upr(y) for a in upr(x))
    role_of = {}
    for c, r, d in tr.role_ax: role_of.setdefault(c, []).append((r, d))
    cl_sub = sum(d in up.get(c, set()) for c, d in he.sub); cl_disj = sum(disj_star(a, b) for a, b in he.disj)
    cl_role = sum(any(r2 == r and d in upr(d2) for c2 in upr(c) for r2, d2 in role_of.get(c2, [])) for c, r, d in he.role_ax)
    res["held"] = {"sub": {"n": len(he.sub), "entailed_hermit": len(ent_sub), "entailed_closure_E34": cl_sub, "T_new": len(he.sub) - len(ent_sub)},
                   "disj": {"n": len(he.disj), "entailed_hermit": len(ent_disj), "entailed_closure_E34": cl_disj, "T_new": len(he.disj) - len(ent_disj)},
                   "role": {"n": len(he.role_ax), "entailed_hermit": len(ent_role), "entailed_closure_E34": cl_role, "T_new": len(he.role_ax) - len(ent_role)}}
    res["T_new_ids"] = {"sub": [[c, d] for c, d in he.sub if f"C{d}" not in anc(c)], "disj": [i for i, x in probes["disj"] if x.name not in unsat_set], "role": [i for i, y in probes["role"] if y.name not in anc(he.role_ax[i][0])]}
    res["entailed_examples"] = {"sub": [f"{tr.concepts[c]} ⊑ {tr.concepts[d]}" for c, d in ent_sub[:10]], "disj": [f"{tr.concepts[he.disj[i][0]]} ⊥ {tr.concepts[he.disj[i][1]]}" for i in ent_disj[:10]], "role": [f"{tr.concepts[he.role_ax[i][0]]} ⊑ ∃{tr.roles[he.role_ax[i][1]]}.{tr.concepts[he.role_ax[i][2]]}" for i in ent_role[:10]]}
    res["consistent"] = len(unsat_named) == 0
res["wall_s"] = time.time() - t0; res["log"] = log
json.dump(res, open(OUT / "metrics.json", "w"), indent=1, default=str)
with open(OUT / "metrics.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["experiment", "type", "metric", "value", "status"])
    for t, v in res.get("held", {}).items():
        for k, x in v.items(): w.writerow(["E8_reasoner", t, k, x, status["outcome"]])
    w.writerow(["E8_reasoner", "all", "unsatisfiable_named_concepts", res.get("unsatisfiable_named_concepts", {}).get("n"), status["outcome"]])
md = [f"# E8/E1 reasoner check — {status['outcome']} ({status['reasoner']}, wall {res['wall_s']:.0f}s)", ""]
if "held" in res:
    md += ["| type | held n | entailed (HermiT) | entailed (closure E34) | T_new genuinely unseen |", "|---|---|---|---|---|"]
    for t, v in res["held"].items(): md.append(f"| {t} | {v['n']} | {v['entailed_hermit']} | {v['entailed_closure_E34']} | {v['T_new']} |")
    md.append(f"\nUnsatisfiable named concepts in T_train: {res['unsatisfiable_named_concepts']['n']}; T_train consistent: {res['consistent']}")
else: md.append(f"error: {status['error']}")
(OUT / "results.md").write_text("\n".join(md)); print("\n".join(md))
