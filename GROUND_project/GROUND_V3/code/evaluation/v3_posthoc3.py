"""V3 POST-HOC round 2, GPU baselines (added after an internal independent review; exploratory, NOT pre-registered). DEV-selected thresholds only.
  Reasoning-only (oc_v3_reason.py): the LLM gets GROUND-ONTO V3's own leaf decisions as text plus the definitions, no image
     -> isolates reasoning from perception. Models: Qwen2.5-VL-7B (text-only) and Qwen2.5-32B-Instruct (4-bit).
  Larger MLLM in context: Qwen2.5-VL-32B (4-bit) B1-c-open on PartialMix (all questions) and B0/B1/B1-c on Bool-V3 (fixed stratified subsets).
Each comparison reports accuracy and V3-minus-baseline with a two-way (image x concept) bootstrap interval on the same questions.
Writes GROUND_V3/results/TABLE_DATA/v3_posthoc3.json (only for the outputs that exist and are complete)."""
import json, os
import numpy as np
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; src = open(V3 + "/code/evaluation/v3_heldout.py").read()
G = {"__name__": "v3_posthoc3"}; exec(src[:src.index("# ======================= HV3-1")].replace('json.dump(OUT', '(lambda *a, **k: None)(OUT'), G)
qt, qd, bt, bd, OV = G["qt"], G["qd"], G["bt"], G["bd"], G["OV"]; metrics, pboot, fit_tau, gb = G["metrics"], G["pboot"], G["fit_tau"], G["gb"]
pm_v3 = G["pm_v3"]; pv3 = G["pv3"]; OUT = {"status": "post-hoc round 2 GPU baselines (after internal review); exploratory"}
K = lambda q: (q["image_id"], q["category"])
def pm_rows(R, tag):
    dq = [q for q in qd if K(q) in R]; ti = [i for i, q in enumerate(qt) if K(q) in R]
    if not dq or not ti: return
    tq = [qt[i] for i in ti]; v3 = [pm_v3[i] for i in ti]
    tau = fit_tau([R[K(q)]["m_bin"] for q in dq], [q["gold3"] == "YES" for q in dq]); binp = ["YES" if R[K(q)]["m_bin"] > tau else "NO" for q in tq]
    rows = {"forced yes/no": binp, "NO read as UNKNOWN": ["YES" if a == "YES" else "UNKNOWN" for a in binp],
            "three-way prompt": [max(("YES", "NO", "UNKNOWN"), key=lambda k: R[K(q)]["tri"][k.lower()]) for q in tq]}
    ref = np.array([a == q["gold3"] for a, q in zip(v3, tq)], float); out = {}
    for k, pred in rows.items():
        c = np.array([a == q["gold3"] for a, q in zip(pred, tq)], float)
        out[k] = {**metrics(pred, tq), "n_test": len(tq), "n_dev": len(dq), "v3_same_questions": 100 * float(ref.mean()),
                  "vs_v3": pboot(ref - c, [q["image_id"] for q in tq], [q["category"] for q in tq])}
    OUT[f"PartialMix_{tag}"] = out
def bv_rows(R, tag, fields=("m_bin",)):
    dq = [q for q in bd if K(q) in R]; tq = [i for i, q in enumerate(bt) if K(q) in R]
    if not tq or not dq: return
    out = {"n_test": len(tq), "n_dev": len(dq), "v3_same_questions": 100 * float(np.mean([pv3[i] == gb[i] for i in tq]))}
    for fld in fields:
        tau = fit_tau([R[K(q)][fld] for q in dq], [q["gold"] for q in dq]); pr = np.array([R[K(bt[i])][fld] > tau for i in tq]); g_ = gb[tq]
        out[fld] = {"acc": 100 * float(np.mean(pr == g_)), "vs_v3": pboot((pv3[tq] == g_).astype(float) - (pr == g_).astype(float), [bt[i]["image_id"] for i in tq], [bt[i]["category"] for i in tq])}
    OUT[f"BoolV3_{tag}"] = out
def load(p, bench=None):
    if not os.path.exists(p): return {}
    R = {}
    for l in open(p):
        r = json.loads(l)
        if bench is None or r.get("bench") == bench: R[(r["image_id"], r["category"])] = r
    return R
for m in ("vl7b", "32b"):
    p = f"{OV}/reason_{m}.jsonl"; pm_rows(load(p, "partialmix"), f"reasoning_only_{m}")
    Rb = load(p, "boolv3")
    if Rb: bv_rows(Rb, f"reasoning_only_{m}")
DONE_Q = "/ceph_data/tahirahmad/GROUND_v2/queue_vn89/done"     # only analyse runs whose queue job completed (no partial outputs)
if os.path.exists(f"{DONE_Q}/V3Pv32_b83203f4b5_s0.json"): pm_rows(load(f"{OV}/partialmix_incontext_vl32b.jsonl"), "vl32b_incontext")
Rv = {}
if not os.path.exists(f"{DONE_Q}/V3Bv32_b83203f4b5_s0.json"): Rv = None
for sp in ("dev", "test"):
    if Rv is not None: Rv.update(load(f"{OV}/baselines_{sp}_user_boolv3_vl32b.jsonl"))
if Rv: bv_rows(Rv, "vl32b_incontext", ("m_B0", "m_B1_rules", "m_B1_compiled"))
print(json.dumps({k: ({kk: (round(vv.get("acc3", vv.get("acc", 0)), 2) if isinstance(vv, dict) else vv) for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in OUT.items()}, indent=1))
json.dump(OUT, open(V3 + "/results/TABLE_DATA/v3_posthoc3.json", "w"), indent=1, default=float)
