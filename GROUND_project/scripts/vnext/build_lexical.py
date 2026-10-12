"""OntoControl lexical-ambiguity variant (pre-registered 2026-10-11). Every nonce category (F1-F3) is RENAMED to a misleading real object name (v2: LVIS objects outside COCO, unused anywhere in the ontology)
name that is NOT one of its own members (e.g. a category named "dog" that means {car, bus}); references between categories are renamed consistently.
Members, images, questions and gold labels are unchanged; F4 redefined words are unchanged. Control ontology/questions are empty (not needed).
Writes user_ontology{SFX}_lex.json, control_ontology{SFX}_lex.json, {dev,test}_{user,control}{SFX}_lex.jsonl, LEXICAL_RENAMES{SFX}.json."""
import json, os, random
W = os.environ.get("VNEXT_W", "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"); O = W + "/ontocontrol"
DRAW = int(os.environ.get("OC_LEX_DRAW", "0"))      # V1 (2026-10-12, after preliminary review): extra independent draws (0 = original)
for sfx in (os.environ["OC_LEX_SFX"].split(",") if os.environ.get("OC_LEX_SFX") is not None else ("", "_o2")):
    sfx = "" if sfx == "o1" else sfx
    U = json.load(open(f"{O}/user_ontology{sfx}.json")); COCO = sorted(json.loads(open(f"{O}/leafscores_fast_gx23_s0.jsonl").readline())["m"])
    # v2 (2026-10-12): v1 drew decoys from COCO names that also appeared as members elsewhere in the ontology, making the rule TEXT
    # ambiguous for in-context/LLM baselines (a member "bed" read as the category renamed "bed"). v2 draws decoys from real LVIS object names
    # that are outside COCO's vocabulary and appear nowhere in the ontology (no rule, no member), so every rule text is unambiguous.
    lv = json.load(open(W + "/ontocontrol_lvis/leaves.json")); c2l = set(json.load(open(W + "/ontocontrol_lvis/coco2lvis.json")).values())
    mentioned = set(U) | {x for d in U.values() for r in d["rules"] for x in r["of"]} | {m for d in U.values() for m in d["members"]}
    pool = sorted(l for l in lv if l not in c2l and l not in mentioned and "(" not in l and l.lower() not in {m.lower() for m in mentioned})
    MODE = os.environ.get("OC_LEX_MODE", "misleading")      # V1: 'neutral' = semantics-preserving renaming to fresh nonce words
    if MODE == "present":     # V1: misleading names of FREQUENT non-COCO LVIS objects (image_count >= 300 on LVIS val) -> 'yes'-biased name prior
        import zipfile as _z
        with _z.ZipFile("/ceph_data/tahirahmad/GROUND_v2/data/lvis/lvis_v1_val.json.zip") as zz: cats = json.loads(zz.read(zz.namelist()[0]))["categories"]
        freq = {c["name"].replace("_", " "): c["image_count"] for c in cats}
        pool = sorted(x for x in pool if freq.get(x, freq.get(x.lower(), 0)) >= 300)
    if MODE == "neutral":
        syl = ["ba", "ko", "ri", "tu", "ze", "mo", "la", "pi", "nu", "fe", "do", "si", "ga", "vu", "re", "ki"]
        r0 = random.Random(f"neutral{sfx}"); vocab = {x.lower() for x in lv} | {c.lower() for c in COCO} | {k.lower() for k in U}
        pool = sorted({"".join(r0.choice(syl) for _ in range(r0.choice([2, 3]))) for _ in range(400)} - vocab - {m.lower() for m in mentioned})
    rng = random.Random(f"lexical-v2{sfx}" + ("-neutral" if MODE == "neutral" else "-present" if MODE == "present" else "") + (f"-draw{DRAW}" if DRAW else "")); used = set(); ren = {}
    for q in sorted(U):
        if U[q]["family"] not in ("F1", "F2", "F3"): continue
        cand = [c for c in pool if c not in used]; ren[q] = rng.choice(cand); used.add(ren[q])
    def R(x): return ren.get(x, x)
    U2 = {}
    for q, d in U.items():
        d2 = json.loads(json.dumps(d))
        for r in d2["rules"]: r["of"] = [R(x) for x in r["of"]]
        U2[R(q)] = d2
    TAG = {"neutral": "_neu", "present": "_pre", "misleading": "_lex"}[MODE] + (f"d{DRAW}" if DRAW else "")
    json.dump(U2, open(f"{O}/user_ontology{sfx}{TAG}.json", "w"), indent=1); json.dump({}, open(f"{O}/control_ontology{sfx}{TAG}.json", "w"))
    json.dump(ren, open(f"{O}/{ {'neutral': 'NEUTRAL', 'present': 'PRESENT', 'misleading': 'LEXICAL'}[MODE] }_RENAMES{sfx}" + (f"_d{DRAW}" if DRAW else "") + ".json", "w"), indent=1)
    for split in ("dev", "test"):
        with open(f"{O}/{split}_user{sfx}{TAG}.jsonl", "w") as f:
            for l in open(f"{O}/{split}_user{sfx}.jsonl"):
                q = json.loads(l); q["original_category"] = q["category"]; q["category"] = R(q["category"]); f.write(json.dumps(q) + "\n")
        open(f"{O}/{split}_control{sfx}{TAG}.jsonl", "w").close()
    print(sfx or "o1", len(ren), "renamed, e.g.", list(ren.items())[:4])
