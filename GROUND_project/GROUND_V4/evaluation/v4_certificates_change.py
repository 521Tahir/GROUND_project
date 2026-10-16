"""GROUND-V4 descriptive analyses T5 (risk-certified answers) and T6 (ontology change). Not part of the confirmatory family (H2, the
certified-error test at alpha = 0.05, is computed by v4_confirmatory.py); run once after the confirmatory analysis, on stored evidence only.
Leaf decisions are the deployed certified tier: the four-source calibrator fitted on CAL-FIT and per-leaf CRC thresholds on CAL-CONF.
Certificates are the V3 certificate objects (ground_onto.certificate: minimised witness for YES/NO, two completions for UNKNOWN, bound to
the concept's dependency closure) with each record carrying its own per-leaf CRC threshold pair; the verifier is the independent Z3 one.

T5  per alpha in {0.01, 0.02, 0.05, 0.10, 0.20}, PartialMix-H TEST, formal gold: certified determinate answers, realised error, mean
    answer-level bound |leaves(f)| * alpha and its independence variant; witness sizes; producer and verifier time per certificate.
    Tamper checks at alpha = 0.05 (every determinate certificate with a non-empty witness): (a) a witness score moved across its threshold,
    (b) a witness value flipped, (c) the store changed under the certificate, (d) the concept's definition changed.
T6  (i) the 11 official Google Product Taxonomy releases mapped to COCO exactly as in V3 (v3_real_versions.py: parsing and the mapping rule
    are imported unchanged), evaluated with the V4 decisions on 100 PartialMix-H TEST images; (ii) six edits to the two policy ontologies
    (scripted by the authors of this study; listed in POLICY_EDITS) on the same images. For each change: incremental = full recompilation,
    answers changed, new leaf queries, stale certificates rejected, unchanged certificates still valid.
Writes GROUND_V4/results/v4_certificates_change.json. OC_V4_SPLIT=dev runs the same code on DEV (dry run)."""
import json, os, sys, time, collections, copy, re, glob, random
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_confirmatory as vc
from ground_onto.compiler import Compiler
from ground_onto.decide import decide, concept_formula
from ground_onto.certificate import make_certificate, verify, closure_hash
from ground_onto.semantics import T, F, U
from conformal.conformal import answer_risk_bound
SPLIT = os.environ.get("OC_V4_SPLIT", "test"); RES = os.environ.get("OC_V4_CC_RES", "/home/tahirahmad/GROUND_project/GROUND_V4/results/v4_certificates_change.json")
COCO = vc.COCO; IMGS = vc.TEST if SPLIT == "test" else vc.CALCONF
p = vc.P(); OUT = {"split": SPLIT, "n_images": len(IMGS)}
def thr_pair(t):   # None components (infeasible CRC side) never fire: encoded as thresholds outside [0, 1]
    lo, hi = t; return [-1.0 if lo is None else lo, 2.0 if hi is None else hi]
def store(i, thr):
    sc = {c: p(i, c) for c in COCO}; th = {c: thr_pair(thr[c]) for c in COCO}
    dec = {c: (T if sc[c] > th[c][1] else F if sc[c] <= th[c][0] else U) for c in COCO}; return dec, sc, th
def certify(C, q, dec, sc, th):
    cert = make_certificate(C, q, dec, scores=sc)
    for r in cert.get("witness", []) + cert.get("known", []): r["threshold"] = th[r["leaf"]]
    return cert
def n_obs(f): return len([v for v in vc._vars(f) if not v.startswith("?")])
# ================================ T5 ================================
O = vc.onto("partialmix_h")["ontology"]; TB = vc.tb(O); C = Compiler(copy.deepcopy(TB), COCO)
Q = [q for q in vc.qs("partialmix_h", "test" if SPLIT == "test" else "dev") if q["image_id"] in set(IMGS)]
T5 = {}
for alpha in (0.01, 0.02, 0.05, 0.10, 0.20):
    thr = vc.crc_per_leaf(p, alpha); S = {}
    n = err = 0; bounds, bounds_ind, wsz, tg, tv = [], [], [], [], []; n_unknown = n_rej = 0; tam = collections.Counter()
    for q in Q:
        i = q["image_id"]
        if i not in S: S[i] = store(i, thr)
        dec, sc, th = S[i]; f = concept_formula(C, q["category"]) if q["category"] in C.R else None
        t0 = time.perf_counter(); cert = certify(C, q["category"], dec, sc, th); tg.append(time.perf_counter() - t0)
        if cert["answer"] in ("REJECTED", "ERROR"): n_rej += 1; continue
        if alpha == 0.05 or cert["answer"] in ("YES", "NO"):
            t0 = time.perf_counter(); ok = verify(cert, TB, COCO, dec, scores=sc); tv.append(time.perf_counter() - t0)
            assert ok, ("certificate does not verify", q)
        if cert["answer"] == "UNKNOWN": n_unknown += 1; continue
        n += 1; err += cert["answer"] != q["gold3"]; k = n_obs(f); bounds.append(answer_risk_bound(k, alpha)); bounds_ind.append(answer_risk_bound(k, alpha, True))
        wsz.append(len(cert["witness"]))
        if alpha == 0.05 and cert["witness"]:
            w0 = cert["witness"][0]; tam["n"] += 1
            c1 = copy.deepcopy(cert); r = c1["witness"][0]; r["score"] = (r["threshold"][0] - 1e-6) if r["value"] == T else (r["threshold"][1] + 1e-6)
            tam["score_moved"] += not verify(c1, TB, COCO, dec, scores=sc)
            c2 = copy.deepcopy(cert); c2["witness"][0]["value"] = F if w0["value"] == T else T; tam["value_flipped"] += not verify(c2, TB, COCO, dec, scores=sc)
            d2 = dict(dec); d2[w0["leaf"]] = U; tam["store_changed"] += not verify(cert, TB, COCO, d2, scores=sc)
            tb2 = copy.deepcopy(TB); key = q["category"]
            tb2[key] = {"formula": {"and": [tb2[key]["formula"], {"has": w0["leaf"]}]}} if "formula" in tb2[key] else {"rules": tb2[key]["rules"] + [{"type": "add", "of": [w0["leaf"]]}]}
            tam["definition_changed"] += not verify(cert, tb2, COCO, dec, scores=sc)
    T5[str(alpha)] = {"questions": len(Q), "certified_determinate": n, "certified_unknown": n_unknown, "rejected_or_error": n_rej, "errors": err,
                      "realised_error": err / max(1, n), "mean_bound": float(np.mean(bounds)) if bounds else None,
                      "mean_bound_independent": float(np.mean(bounds_ind)) if bounds_ind else None,
                      "witness_size": {"mean": float(np.mean(wsz)) if wsz else None, "median": float(np.median(wsz)) if wsz else None, "max": max(wsz) if wsz else None},
                      "producer_ms": {"p50": 1000 * float(np.median(tg)), "p95": 1000 * float(np.percentile(tg, 95))},
                      "verifier_ms": {"p50": 1000 * float(np.median(tv)), "p95": 1000 * float(np.percentile(tv, 95)), "n": len(tv)} if tv else None,
                      **({"tamper": dict(tam)} if alpha == 0.05 else {})}
    print("T5", alpha, {k: v for k, v in T5[str(alpha)].items() if k not in ("producer_ms",)}, flush=True)
OUT["T5"] = T5
# ================================ T6 ================================
THR = vc.crc_per_leaf(p, vc.ALPHA); CH = sorted(random.Random("v4change").sample(sorted(IMGS), min(100, len(IMGS)))); ST = {i: store(i, THR) for i in CH}
def transition(A, B, used_leaves, new_leaves):
    added = sorted(set(B) - set(A)); removed = sorted(set(A) - set(B)); changed = sorted(k for k in set(A) & set(B) if A[k] != B[k])
    tr = {"concepts_added": len(added), "concepts_removed": len(removed), "definitions_changed": len(changed)}
    if not (added or removed or changed): return tr
    Ci = Compiler(copy.deepcopy(A), COCO); t0 = time.perf_counter(); aff_total = 0
    for k in removed: _, aff = Ci.apply({"op": "delete", "concept": k}); aff_total += len(aff)
    for k in added + changed: _, aff = Ci.apply({"op": "set", "concept": k, "definition": B[k]}); aff_total += len(aff)
    t_inc = 1000 * (time.perf_counter() - t0); t0 = time.perf_counter(); Cf = Compiler(copy.deepcopy(B), COCO); t_full = 1000 * (time.perf_counter() - t0)
    Ca = Compiler(copy.deepcopy(A), COCO); both = sorted(set(A) & set(B)); n_ans = n_chg = 0; stale_ok = stale_n = keep_ok = keep_n = 0
    for i in CH:
        dec, sc, th = ST[i]
        for k in both:
            x, y = decide(Ca, k, dec)[0], decide(Cf, k, dec)[0]; n_ans += 1; n_chg += (x != y)
            cert = certify(Ca, k, dec, sc, th); okB = verify(cert, B, COCO, dec, scores=sc)
            if closure_hash(A, k) != closure_hash(B, k): stale_n += 1; stale_ok += (not okB)
            else: keep_n += 1; keep_ok += okB
    tr.update({"incremental_equals_full": Ci.R == Cf.R, "affected_concepts": aff_total, "t_incremental_ms": t_inc, "t_full_ms": t_full,
               "answers_compared": n_ans, "answers_changed": n_chg, "new_leaf_queries_per_image": len(new_leaves), "new_leaves": sorted(new_leaves),
               "stale_certificates_detected": [stale_ok, stale_n], "unchanged_certificates_still_valid": [keep_ok, keep_n]})
    return tr
# (i) real taxonomy releases: parsing + COCO mapping imported unchanged from V3
_src = open("/home/tahirahmad/GROUND_project/GROUND_V3/code/evaluation/v3_real_versions.py").read(); G = {}
exec(_src[:_src.index("_hs = open(")], G)
VERS = G["VERS"]; OUT["T6_versions"] = [{"version": v["version"], "taxonomy_nodes": v["n_nodes"], "groundable_concepts": len(v["onto"])} for v in VERS]
used = set().union(*VERS[0]["members"].values()) if VERS and VERS[0]["members"] else set(); OUT["T6_real"] = []
for a, b in zip(VERS, VERS[1:]):
    new = (set().union(*b["members"].values()) if b["members"] else set()) - used; used |= new
    tr = {"from": a["version"], "to": b["version"], **transition(a["onto"], b["onto"], used, new)}; OUT["T6_real"].append(tr)
    print("T6 real", {k: v for k, v in tr.items() if k != "new_leaves"}, flush=True)
# (ii) policy edits (written by the study authors; applied one after another to the PartialMix-H ontology)
def _add(k, x): return lambda tb: tb[k]["rules"][0]["of"].append(x)
def _rem(k, x): return lambda tb: tb[k]["rules"][0]["of"].remove(x)
def _setf(k, f): return lambda tb: tb.__setitem__(k, {"formula": f})
H = lambda x: {"has": x}; N = lambda f: {"not": f}; A_ = lambda *a: {"and": list(a)}
POLICY_EDITS = [
    ("sharp tools: add forks", _add("sharp tools", "fork")),
    ("glassware: add cups", _add("glassware", "cup")),
    ("seating: remove benches", _rem("seating", "bench")),
    ("unattended cooking: also requires no dog", _setf("unattended cooking", A_(H("ignition sources"), N(H("people")), N(H("dog"))))),
    ("clear walkway: also requires no chair", _setf("clear walkway", A_(N(H("tripping hazards")), N(H("chair"))))),
    ("animals: remove birds", _rem("animals", "bird")),
]
def leaves_used(tb):
    Cx = Compiler(copy.deepcopy(tb), COCO); acc = set()
    for k in tb:
        f = concept_formula(Cx, k) if k in Cx.R else None
        if f is not None: acc |= {v for v in vc._vars(f) if not v.startswith("?")}
    return acc
cur = copy.deepcopy(TB); OUT["T6_policy"] = []
for label, fn in POLICY_EDITS:
    nxt = copy.deepcopy(cur); fn(nxt); new = leaves_used(nxt) - leaves_used(cur)
    tr = {"edit": label, **transition(cur, nxt, None, new)}; OUT["T6_policy"].append(tr); cur = nxt
    print("T6 policy", {k: v for k, v in tr.items() if k != "new_leaves"}, flush=True)
os.makedirs(os.path.dirname(RES), exist_ok=True); json.dump(OUT, open(RES, "w"), indent=1, default=float); print("wrote", RES)
