"""Compiler stress test (added after the preliminary review): where do symbolic and LLM compilation differ beyond the benchmark?
Concepts (ontocontrol/user_ontology_stress.json, built by scripts/vnext/build_ontocontrol_stress.py): D4-D10 deep chains, E inherited removals,
I-cycle / I-contradiction / I-attribute (invalid or outside the fragment), V-oov (a member outside the vocabulary).
Reference = v1_fragment_compiler (ok / invalid / partial). Every compiler was allowed to answer 'ANSWER: INVALID' (OC_ALLOW_INVALID).
Outcome per concept: valid concepts -> exact | omission | addition | both | refused(false refusal); invalid -> refused(correct) | silent list;
OOV -> refused | list of the in-vocabulary members (silent partial) | other. Writes results/TABLE_DATA/stress.json."""
import json, os, sys, collections
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"; O = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/ontocontrol"
sys.path.insert(0, V1 + "/code"); from v1_fragment_compiler import compile_tbox
T = json.load(open(f"{O}/user_ontology_stress.json")); COCO = sorted(json.loads(open(f"{O}/leafscores_fast_gx23_s0.jsonl").readline())["m"])
REF = compile_tbox({k: {"rules": v["rules"]} for k, v in T.items()}, COCO)
targets = {k: v for k, v in T.items() if v.get("expect")}
def fam(k): f = targets[k]["family"]; return "D" if f.startswith("D") else f
OUT = {"reference": {}, "compilers": {}}
for k in targets:
    r = REF[k]; OUT["reference"][k] = {"family": targets[k]["family"], "status": r.status, "members": sorted(r.leaves), "matches_expect": r.status == targets[k]["expect"]["status"]}
for tag, suf in (("B2-7B", ""), ("B2-32B", "_32b"), ("B2-32B-CoT", "_32b_cot")):
    p = f"{O}/llm_compiled_stress{suf}.json"
    if not os.path.exists(p): print(tag, "missing"); continue
    C = json.load(open(p)); per = {}; cnt = collections.defaultdict(collections.Counter)
    for k in targets:
        v = C.get(f"user:{k}")
        if v is None: per[k] = "missing"; cnt[fam(k)]["missing"] += 1; continue
        refused = "invalid" in v["raw"].lower(); mem = set(v["members"]); st = REF[k].status; L = set(REF[k].leaves)
        if st == "ok": o = "refused (false)" if refused else ("exact" if mem == L else "omission" if mem < L else "addition" if mem > L else "omission+addition")
        elif st == "invalid": o = "refused (correct)" if refused else "silent list"
        else: o = "refused" if refused else ("in-vocabulary members only" if mem == L else "other list")
        per[k] = o; cnt[fam(k)][o] += 1
    OUT["compilers"][tag] = {"per_concept": per, "by_family": {f: dict(c) for f, c in sorted(cnt.items())},
                             "gen_s_mean": sum(v.get("gen_s") or 0 for v in C.values()) / max(1, len(C))}
json.dump(OUT, open(V1 + "/results/TABLE_DATA/stress.json", "w"), indent=1)
print("reference matches expectations:", all(v["matches_expect"] for v in OUT["reference"].values()))
for tag, r in OUT["compilers"].items(): print(tag, r["by_family"])
