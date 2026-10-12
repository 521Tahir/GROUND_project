"""2026-10-12 harness fix: re-parse every stored B2 compiler output (llm_compiled*.json, COCO vocabulary) with the longest-match-first parser now in
oc_llm_compile.py. The raw generated text is unchanged; only the member list derived from it changes. The original file is preserved byte-for-byte
in ontocontrol/_superseded_parser_v1/ the first time it is seen (never overwritten there). Idempotent. Prints per-file changes."""
import json, glob, os, re, shutil, sys
O = os.environ.get("VNEXT_W", "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z") + "/ontocontrol"
COCO = sorted(json.loads(open(f"{O}/leafscores_fast_gx23_s0.jsonl").readline())["m"])
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "oc_llm_compile.py")).read()
ns = {"COCO": COCO, "re": re}; exec(src[src.index("def parse_members"):src.index("res = {}; LAST")], ns); parse_members = ns["parse_members"]
for f in sorted(glob.glob(f"{O}/llm_compiled*.json")):
    sup = f"{O}/_superseded_parser_v1/{os.path.basename(f)}"
    d = json.load(open(f)); changed = 0
    if any(isinstance(v, dict) and v.get("parser") == "longest-match-v2" for v in d.values()) and os.path.exists(sup): print(os.path.basename(f), "already reparsed"); continue
    if not os.path.exists(sup): shutil.copy2(f, sup)
    for k, v in d.items():
        if not isinstance(v, dict) or "raw" not in v: continue
        new = parse_members(v["raw"].lower()); rm = sorted(v["reasoner_members"])
        changed += new != sorted(v["members"])
        v.update({"members": new, "exact": new == rm, "missing": sorted(set(rm) - set(new)), "extra": sorted(set(new) - set(rm)), "parser": "longest-match-v2"})
    json.dump(d, open(f + ".tmp", "w"), indent=1); os.replace(f + ".tmp", f)
    print(f"{os.path.basename(f):45s} changed {changed}")
