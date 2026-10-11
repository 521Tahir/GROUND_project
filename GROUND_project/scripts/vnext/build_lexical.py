"""OntoControl lexical-ambiguity variant (pre-registered 2026-10-11). Every nonce category (F1-F3) is RENAMED to a misleading real COCO class
name that is NOT one of its own members (e.g. a category named "dog" that means {car, bus}); references between categories are renamed consistently.
Members, images, questions and gold labels are unchanged; F4 redefined words are unchanged. Control ontology/questions are empty (not needed).
Writes user_ontology{SFX}_lex.json, control_ontology{SFX}_lex.json, {dev,test}_{user,control}{SFX}_lex.jsonl, LEXICAL_RENAMES{SFX}.json."""
import json, os, random
W = os.environ.get("VNEXT_W", "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"); O = W + "/ontocontrol"
for sfx in ("", "_o2"):
    U = json.load(open(f"{O}/user_ontology{sfx}.json")); COCO = sorted(json.loads(open(f"{O}/leafscores_fast_gx23_s0.jsonl").readline())["m"])
    rng = random.Random(f"lexical{sfx}"); used = set(); ren = {}
    for q in sorted(U):
        if U[q]["family"] not in ("F1", "F2", "F3"): continue
        cand = [c for c in COCO if c not in U[q]["members"] and c not in used]; ren[q] = rng.choice(cand); used.add(ren[q])
    def R(x): return ren.get(x, x)
    U2 = {}
    for q, d in U.items():
        d2 = json.loads(json.dumps(d))
        for r in d2["rules"]: r["of"] = [R(x) for x in r["of"]]
        U2[R(q)] = d2
    json.dump(U2, open(f"{O}/user_ontology{sfx}_lex.json", "w"), indent=1); json.dump({}, open(f"{O}/control_ontology{sfx}_lex.json", "w"))
    json.dump(ren, open(f"{O}/LEXICAL_RENAMES{sfx}.json", "w"), indent=1)
    for split in ("dev", "test"):
        with open(f"{O}/{split}_user{sfx}_lex.jsonl", "w") as f:
            for l in open(f"{O}/{split}_user{sfx}.jsonl"):
                q = json.loads(l); q["original_category"] = q["category"]; q["category"] = R(q["category"]); f.write(json.dumps(q) + "\n")
        open(f"{O}/{split}_control{sfx}_lex.jsonl", "w").close()
    print(sfx or "o1", len(ren), "renamed, e.g.", list(ren.items())[:4])
