"""Candidate contribution C (M6/M8): ontology changes. For each base (o1, o2, WordNet on the historical images with A4 evidence; Retail on the
fresh images with A4-plain evidence) and each of 30 versions:
  symbolic   full recompilation time vs incremental update time (ground_onto.Compiler.apply), #affected and #changed concepts,
             equality incremental == full (P10);
  evidence   leaf evidence needed by the version's questions that was not needed by any earlier version (new visual queries) vs reused;
  LLM        fair incremental 32B-CoT (oc_v2_edit_compile.py): #categories compiled this version, generation seconds, #categories whose
             members differ from the reasoner's (exact rate), and #wrong categories introduced by this edit;
  answers    TEST accuracy under the edited semantics (gold = any member of the version's compiled extension present, exhaustive COCO labels)
             for GROUND-ONTO vs the incremental LLM lists with the same evidence and DEV threshold of the base benchmark.
Writes GROUND_V2/results/TABLE_DATA/edits.json."""
import json, os, sys, time, copy, collections
import numpy as np
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"; V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; sys.path.insert(0, V2 + "/code")
from ground_onto.compiler import Compiler
exec(open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0])
src = open(V1 + "/code/v1_name_intervention.py").read(); exec(src[src.index("def fit_tau"):src.index("def boot_delta")])
E = O + "/v2/edits"; OUT = {}
def tbox_of(v): return {k: {"rules": d["rules"]} for k, d in v.items()}
# Retail runs on the FRESH val2014 images with A4-plain evidence: the calibrator, evidence, gold (train+val labels) and the LVIS-overlap
# exclusion are taken verbatim from the head of v2_heldout.py (everything before its generic evaluation code).
_hs = open(V2 + "/code/evaluation/v2_heldout.py").read(); H = {}; exec(_hs[:_hs.index("# ---------------- generic evaluation of one benchmark")], H)
QS = {"o1": ("", O), "o2": ("_o2", O), "WordNet": ("_wn", O), "Retail": ("_retail_2021", O + "/v2")}
for base, (sfx, qdir) in QS.items():
    if not os.path.exists(f"{E}/{base}/v30.json"): continue
    vers = [json.load(open(f"{E}/{base}/v{k}.json")) for k in range(31)]; LL = json.load(open(f"{E}/{base}/llm_cot.json")) if os.path.exists(f"{E}/{base}/llm_cot.json") else None
    if base == "Retail":
        if not H["READY"]: OUT[base] = {"status": "PENDING: fresh evidence (V2L, V2W) not available"}; continue
        okq = lambda q: q["image_id"] in H["READY"]; sc = H["p"]; GD = H["GOLD"]
    else:
        okq = lambda q: q["image_id"] in LF and q["image_id"] in OW; sc = lambda i, c: prob(CAL2, feat2, i, c); GD = GOLD
    qd = [q for q in (json.loads(l) for l in open(f"{qdir}/dev_user{sfx}.jsonl")) if okq(q)]
    qt = [q for q in (json.loads(l) for l in open(f"{qdir}/test_user{sfx}.jsonl")) if okq(q)]
    # questions per version: base questions whose category still exists (renamed categories are followed through the rename log)
    log = json.load(open(f"{E}/{base}/stream.json")); alias = {}
    C = Compiler(tbox_of(vers[0]), LEAVES); rows = []; used_leaves = set(); qcats = sorted({q["category"] for q in qt})
    base_tau = None
    for k in range(31):
        T_ = tbox_of(vers[k]); t0 = time.perf_counter(); Cf = Compiler(T_, LEAVES); t_full = time.perf_counter() - t0
        if k > 0:
            prev = tbox_of(vers[k - 1]); t0 = time.perf_counter(); n_aff = n_ch = 0
            for q in sorted(set(prev) | set(T_)):
                if prev.get(q) != T_.get(q):
                    ch, aff = C.apply({"op": "delete", "concept": q} if q not in T_ else {"op": "set", "concept": q, "definition": T_[q]})
                    n_aff += len(aff); n_ch += len(ch)
            t_inc = time.perf_counter() - t0; same = (C.R == Cf.R)
        else: t_inc, n_aff, n_ch, same = t_full, len(T_), len(T_), True
        e = log[k - 1] if k > 0 else None
        if e and e["type"] == "rename": alias[e["info"][0]] = e["info"][1]
        def cur(name):
            while name in alias: name = alias[name]
            return name
        mem = {q: set(Cf.R[q].leaves) for q in T_ if Cf.R[q].status != "rejected"}
        need = set().union(*[mem.get(cur(c), set()) for c in qcats]) if qcats else set(); new_leaves = need - used_leaves; used_leaves |= need
        row = {"k": k, "edit": e["type"] if e else None, "t_full_ms": 1000 * t_full, "t_incremental_ms": 1000 * t_inc, "affected": n_aff, "changed": n_ch,
               "incremental_equals_full": same, "concepts": len(T_), "leaves_needed": len(need), "new_leaves_needed": len(new_leaves)}
        # answers under the edited semantics
        def gold(q): return bool(mem.get(cur(q["category"]), set()) & GD[q["image_id"]])
        live = [q for q in qt if cur(q["category"]) in mem and mem[cur(q["category"])]]
        livd = [q for q in qd if cur(q["category"]) in mem and mem[cur(q["category"])]]
        f_on = lambda q: max(sc(q["image_id"], c) for c in mem[cur(q["category"])])
        if base_tau is None: base_tau = fit_tau([f_on(q) for q in livd], [gold(q) for q in livd])
        row["acc_onto"] = 100 * np.mean([(f_on(q) > base_tau) == gold(q) for q in live]); row["n_questions"] = len(live)
        if LL and str(k) in LL:
            V_ = LL[str(k)]; lm = {q: set(v["members"]) for q, v in V_.items()}
            row["llm_compiled_now"] = sum(not v["reused"] for v in V_.values()); row["llm_gen_s"] = float(sum(v["gen_s"] for v in V_.values() if not v["reused"]))
            row["llm_wrong_categories"] = sum(lm.get(q, set()) != mem.get(q, set()) for q in mem)
            f_l = lambda q: max((sc(q["image_id"], c) for c in lm.get(cur(q["category"]), set())), default=-1)
            row["acc_llm"] = 100 * np.mean([(f_l(q) > base_tau) == gold(q) for q in live])
            row["llm_wrong_on_questions"] = int(sum(lm.get(cur(q["category"]), set()) != mem[cur(q["category"])] for q in live))
        rows.append(row)
    OUT[base] = {"rows": rows, "summary": {
        "incremental_equals_full_all": all(r["incremental_equals_full"] for r in rows),
        "mean_t_full_ms": float(np.mean([r["t_full_ms"] for r in rows[1:]])), "mean_t_incremental_ms": float(np.mean([r["t_incremental_ms"] for r in rows[1:]])),
        "mean_affected": float(np.mean([r["affected"] for r in rows[1:]])), "mean_changed": float(np.mean([r["changed"] for r in rows[1:]])),
        "new_leaf_queries_total": int(sum(r["new_leaves_needed"] for r in rows[1:])), "mean_acc_onto": float(np.mean([r["acc_onto"] for r in rows])),
        **({"mean_acc_llm": float(np.mean([r["acc_llm"] for r in rows if "acc_llm" in r])), "llm_total_gen_s_after_v0": float(sum(r.get("llm_gen_s", 0) for r in rows[1:])),
            "llm_calls_after_v0": int(sum(r.get("llm_compiled_now", 0) for r in rows[1:])), "versions_with_llm_errors": int(sum(r.get("llm_wrong_categories", 0) > 0 for r in rows)),
            "mean_llm_wrong_categories": float(np.mean([r.get("llm_wrong_categories", 0) for r in rows]))} if LL else {})}}
    print(base, OUT[base]["summary"])
json.dump(OUT, open(V2 + "/results/TABLE_DATA/edits.json", "w"), indent=1, default=float)
