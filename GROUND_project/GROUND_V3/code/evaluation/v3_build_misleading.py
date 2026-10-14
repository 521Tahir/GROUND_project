"""POST-HOC (internal review round 2): misleading-name variant of Bool-V3. Every scene concept's nonce name is replaced by a real scene name
assigned by a fixed hash (sha1('v3misl|'+name)); formulas, images, questions and gold labels are unchanged, so the real names carry a prior
meaning unrelated to (hence misleading about) each definition. Writes ontocontrol/v3/{user_ontology,dev_user,test_user}_boolv3misl.*"""
import json, hashlib
OV = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/ontocontrol/v3"
PLACES = ["kitchen", "office", "beach", "park", "street", "bedroom", "bathroom", "garden", "farm", "airport", "train station", "harbor", "classroom",
          "restaurant", "market", "stadium", "highway", "campsite", "living room", "garage", "bakery", "library", "zoo", "ski slope", "picnic",
          "parking lot", "playground", "workshop", "dining room", "bus stop", "riverbank", "forest trail", "rooftop", "hospital ward", "hotel lobby", "construction site"]
NAMES = [f"{p} {s}" for s in ("scene", "setting", "view") for p in PLACES]
U = json.load(open(f"{OV}/user_ontology_boolv3.json")); scenes = sorted(k for k, v in U.items() if v.get("scene"))
order = sorted(range(len(NAMES)), key=lambda i: hashlib.sha1(f"v3misl|{NAMES[i]}".encode()).hexdigest())
pick = sorted(scenes, key=lambda k: hashlib.sha1(f"v3misl|{k}".encode()).hexdigest())
assert len(pick) <= len(NAMES), (len(pick), len(NAMES))
MAP = {k: NAMES[order[i]] for i, k in enumerate(pick)}
def ren(f):
    if isinstance(f, dict): return {k: (MAP.get(v, v) if k == "scene" and isinstance(v, str) else ren(v)) for k, v in f.items()}
    if isinstance(f, list): return [ren(x) for x in f]
    return f
U2 = {MAP.get(k, k): (dict(v, formula=ren(v["formula"])) if "formula" in v else v) for k, v in U.items()}
json.dump(U2, open(f"{OV}/user_ontology_boolv3misl.json", "w"), indent=1); json.dump(MAP, open(f"{OV}/boolv3misl_name_map.json", "w"), indent=1)
for sp in ("dev", "test"):
    with open(f"{OV}/{sp}_user_boolv3misl.jsonl", "w") as fh:
        for l in open(f"{OV}/{sp}_user_boolv3.jsonl"): q = json.loads(l); q["category"] = MAP[q["category"]]; fh.write(json.dumps(q) + "\n")
print(len(MAP), "scene concepts renamed; e.g.", list(MAP.items())[:3])
