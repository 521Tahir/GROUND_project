"""V3 Phase 2: certificates at scale with the V3 producer (exact SAT) and the V3 verifier (raw definitions + Z3, deployed band as input).
Original V2 description follows.
Candidate A / C2: certificates at scale. For every TEST question of
  o1-Bool (historical, A4 evidence, V2 band from m3_semantics.json),
  Retail-CLOSED, Retail-OPEN (partial ontology) and Bool-V2 (fresh, A4-plain evidence, V2 band from heldout.json),
build a certificate with ground_onto.certificate.make_certificate and check it with the independent verifier. Reports: verification rate
(must be 100%), answer distribution, witness size for YES/NO (minimal set vs. number of leaves in the formula), UNKNOWN certificates with both
completions, and three tamper tests per certificate: (i) flip one certified leaf decision in the decision store, (iii) move the evidence store's
score of one certified leaf into the band, (ii) change the ontology
version (drop one operand of the queried concept's definition) — verification must fail in both. Writes results/TABLE_DATA/certificates.json."""
import json, sys, random, copy, time, tracemalloc
import numpy as np
V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; sys.path.insert(0, V3 + "/code")
from ground_onto.compiler import Compiler
from ground_onto.certificate import make_certificate, verify
from ground_onto.semantics import T, F, U
_hs = open(V2 + "/code/evaluation/v2_heldout.py").read(); H = {}; exec(_hs[:_hs.index("# ---------------- generic evaluation of one benchmark")], H)
LEAVES = H["LEAVES"]; OV = H["OV"]; O = H["O"]
def tb(U_): return {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in U_.items()}
def run(name, tbox, qs, prob, lo, hi):
    C = Compiler(tbox, LEAVES); rng = random.Random(0); st = {"n": 0, "verified": 0, "answers": {}, "witness_sizes": [], "formula_leaves": [], "unknown_with_both": 0,
                                                             "tamper_decision_detected": 0, "tamper_decision_applicable": 0, "tamper_ontology_detected": 0, "tamper_ontology_applicable": 0, "tamper_score_detected": 0, "tamper_score_applicable": 0, "ms": []}
    for q in qs:
        sc = {c: prob(q["image_id"], c) for c in LEAVES}; dec = {c: (T if sc[c] > hi else F if sc[c] <= lo else U) for c in LEAVES}
        tracemalloc.start(); t0 = time.perf_counter(); cert = make_certificate(C, q["category"], dec, scores=sc, band=(lo, hi)); t1 = time.perf_counter()
        ok = verify(cert, tbox, LEAVES, dec, scores=sc, band=(lo, hi)); t2 = time.perf_counter(); peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
        st["ms"].append(1000 * (t2 - t0)); st.setdefault("gen_ms", []).append(1000 * (t1 - t0)); st.setdefault("ver_ms", []).append(1000 * (t2 - t1)); st.setdefault("peak_kb", []).append(peak / 1024)
        st["n"] += 1; st["verified"] += ok; st["answers"][cert["answer"]] = st["answers"].get(cert["answer"], 0) + 1
        if cert["answer"] in ("YES", "NO"):
            st["witness_sizes"].append(len(cert["witness"])); st["formula_leaves"].append(len(set(C.R[q["category"]].leaves)) if C.R[q["category"]].leaves else None)
            w = rng.choice(cert["witness"]) if cert["witness"] else None
            if w:
                d2 = dict(dec); d2[w["leaf"]] = {T: F, F: T}[w["value"]]; st["tamper_decision_applicable"] += 1; st["tamper_decision_detected"] += not verify(cert, tbox, LEAVES, d2, scores=sc, band=(lo, hi))
                # score tamper: the evidence store's score for a certified leaf moves into the band (the recorded decision no longer follows)
                s2 = dict(sc); s2[w["leaf"]] = (lo + hi) / 2; st["tamper_score_applicable"] += 1; st["tamper_score_detected"] += not verify(cert, tbox, LEAVES, dec, scores=s2, band=(lo, hi))
        elif cert["answer"] == "UNKNOWN": st["unknown_with_both"] += bool(cert.get("completion_true") and cert.get("completion_false"))
        # ontology tamper: alter the queried concept's definition (drop its first operand or first formula conjunct/disjunct)
        t2 = copy.deepcopy(tbox); d_ = t2[q["category"]]
        if "rules" in d_ and len(d_["rules"][0]["of"]) > 1: d_["rules"][0]["of"] = d_["rules"][0]["of"][1:]
        elif "formula" in d_:
            k = next(iter(d_["formula"]))
            if k in ("and", "or") and len(d_["formula"][k]) > 1: d_["formula"][k] = d_["formula"][k][1:]
            else: d_["formula"] = {"not": d_["formula"]}
        else: t2 = None
        if t2 is not None: st["tamper_ontology_applicable"] += 1; st["tamper_ontology_detected"] += not verify(cert, t2, LEAVES, dec, scores=sc, band=(lo, hi))
    ws = st.pop("witness_sizes"); fl = [x for x in st.pop("formula_leaves") if x]; ms = st.pop("ms"); gm = st.pop("gen_ms", []); vm = st.pop("ver_ms", []); pk = st.pop("peak_kb", [])
    st.update({"gen_ms_median": float(np.median(gm)), "gen_ms_p95": float(np.percentile(gm, 95)), "ver_ms_median": float(np.median(vm)), "ver_ms_p95": float(np.percentile(vm, 95)),
               "peak_kb_median": float(np.median(pk)), "peak_kb_max": float(max(pk)), "answers_error": st["answers"].get("ERROR", 0)})
    st.update({"verified_pct": 100 * st["verified"] / st["n"], "mean_witness": float(np.mean(ws)) if ws else None, "max_witness": int(max(ws)) if ws else None,
               "mean_formula_leaves": float(np.mean(fl)) if fl else None, "ms_per_cert_mean": float(np.mean(ms))})
    print(name, {k: v for k, v in st.items()}); return st
OUT = {}
# historical o1-Bool, A4 evidence, V2 band from M3
exec(open("/home/tahirahmad/GROUND_project/GROUND_V1/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0], G := {})
m3 = json.load(open(V2 + "/results/TABLE_DATA/m3_semantics.json"))["o1-Bool"]["v2_banded"]
Ub = json.load(open(f"{O}/user_ontology_bool.json")); qb = [q for q in map(json.loads, open(f"{O}/test_user_bool.jsonl")) if q["image_id"] in G["LF"] and q["image_id"] in G["OW"]]
OUT["o1-Bool (historical)"] = run("o1-Bool", tb(Ub), qb, lambda i, c: G["prob"](G["CAL2"], G["feat2"], i, c), m3["lo"], m3["hi"])
# fresh benchmarks
import os
hp = V2 + "/results/TABLE_DATA/heldout.json"
if os.path.exists(hp) and H["READY"]:
    h = json.load(open(hp))
    for bm, onto, sfx in (("Retail-CLOSED", "user_ontology_retail_2021.json", "_retail_2021"), ("Bool-V2", "user_ontology_boolv2.json", "_boolv2")):
        r = h.get(bm, {}).get("v2_rule")
        if not r: continue
        U_ = json.load(open(f"{OV}/{onto}")); qs = [q for q in map(json.loads, open(f"{OV}/test_user{sfx}.jsonl")) if q["image_id"] in H["READY"]]
        OUT[bm] = run(bm, tb(U_), qs, H["p"], r["lo"], r["hi"])
        if bm == "Retail-CLOSED":
            to = {k: {"rules": [{"type": "union", "of": v["rules"][0]["of"] + [f"unmapped product types of {k}"]}]} for k, v in U_.items()}
            OUT["Retail-OPEN"] = run("Retail-OPEN", to, qs, H["p"], r["lo"], r["hi"])
else: OUT["fresh"] = "PENDING: heldout.json / fresh evidence"
json.dump(OUT, open(V3 + "/results/TABLE_DATA/v3_certificates.json", "w"), indent=1, default=float)
