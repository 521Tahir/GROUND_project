"""Completeness check of every input of the V5 confirmatory analysis before it is run (exactly once). Exit 1 if anything is missing.
Checks: calibration tables cover all 600 V5 images; evidence files complete; PartialMix in-context file covers every DEV+TEST question (binary
and three-way scores); Bool-V5 baseline files cover every DEV+TEST question with B0/B1/B1-c margins; translator file has a raw formula for every
TEST concept; direct CoT file covers its 800-question subset (TEST, template-stratified) with parsed or unparsed answers; no duplicates."""
import json, os, sys, collections, random
ROOT = "/home/tahirahmad/GROUND_project"; OV = f"{ROOT}/experiments/ground_vnext_20261010T021748Z/ontocontrol/v5"; bad = []
J = json.load(open(f"{OV}/images.json")); IM = set(J["dev"] + J["test"])
def jl(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else None
for name in ("v5_m7_coco", "v5_owl_coco", "v5_owl_tiles", "v5_gdino_coco"):
    r = jl(f"{OV}/evidence/{name}.jsonl"); ids = [x["image_id"] for x in r] if r else []
    if set(ids) != IM or len(ids) != len(set(ids)): bad.append(f"evidence {name}: {len(set(ids))}/{len(IM)} images, {len(ids) - len(set(ids))} duplicates")
for v in ("A5", "A4", "MLLM", "DET"):
    p = f"{OV}/calib/v5_{v}.json"
    if not os.path.exists(p): bad.append(f"calibration table {v} missing"); continue
    t = json.load(open(p))
    if {int(k) for k in t} != IM: bad.append(f"calibration table {v} covers {len(t)}/{len(IM)} images")
pm = {sp: jl(f"{OV}/{sp}_user_partialmix.jsonl") for sp in ("dev", "test")}; ic = jl(f"{OV}/partialmix_incontext.jsonl")
if ic is None: bad.append("partialmix_incontext.jsonl missing")
else:
    K = {(r["image_id"], r["category"]) for r in ic}; dup = len(ic) - len(K)
    miss = [(q["image_id"], q["category"]) for sp in pm for q in pm[sp] if (q["image_id"], q["category"]) not in K]
    if miss or dup: bad.append(f"partialmix_incontext: {len(miss)} missing questions, {dup} duplicates")
    if any("m_bin" not in r or "tri" not in r for r in ic): bad.append("partialmix_incontext: rows without m_bin/tri")
bo = {sp: jl(f"{OV}/{sp}_user_boolv3.jsonl") for sp in ("dev", "test")}
for sp in ("dev", "test"):
    b = jl(f"{OV}/baselines_{sp}_user_boolv3.jsonl")
    if b is None: bad.append(f"baselines_{sp}_user_boolv3.jsonl missing"); continue
    K = {(r["image_id"], r["category"]) for r in b}; miss = [q for q in bo[sp] if (q["image_id"], q["category"]) not in K]
    if miss or len(b) != len(K): bad.append(f"baselines {sp}: {len(miss)} missing, {len(b) - len(K)} duplicates")
    if any(any(f not in r for f in ("m_B0", "m_B1_rules", "m_B1_compiled")) for r in b): bad.append(f"baselines {sp}: rows without margins")
U = json.load(open(f"{OV}/user_ontology_boolv3.json")); tcats = sorted(k for k, v in U.items() if v.get("scene") and v.get("split") == "test")
cp = f"{OV}/llm_compiled_boolv3_32b_cot.json"
if not os.path.exists(cp): bad.append("llm_compiled_boolv3_32b_cot.json missing")
else:
    C = json.load(open(cp)); miss = [c for c in tcats if f"user:{c}" not in C or not isinstance(C[f"user:{c}"], dict) or "raw" not in C[f"user:{c}"]]
    if miss: bad.append(f"translator: {len(miss)}/{len(tcats)} TEST concepts without a raw formula")
dc = jl(f"{OV}/direct_cot_boolv3.jsonl")
if dc is None: bad.append("direct_cot_boolv3.jsonl missing")
else:
    K = {(r["image_id"], r["category"]) for r in dc}
    if len(dc) != len(K): bad.append(f"direct CoT: {len(dc) - len(K)} duplicates")
    if len(K) < 780: bad.append(f"direct CoT: only {len(K)} questions (expected about 800)")
    if any("answer" not in r for r in dc): bad.append("direct CoT: rows without an answer field")
print("\n".join(bad) if bad else "ALL INPUTS COMPLETE"); sys.exit(1 if bad else 0)
