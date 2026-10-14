"""POST-HOC support for the reasoning-only baseline: writes ontocontrol/v3/leaf_decisions_v3.json with GROUND-ONTO V3's own banded leaf
decisions (T/F/U per COCO leaf) on every V3 image, using the DEV-selected bands recorded in results/TABLE_DATA/v3_heldout.json."""
import json
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; src = open(V3 + "/code/evaluation/v3_heldout.py").read()
G = {}; exec(src[:src.index("# ======================= PartialMix")], G)
H = json.load(open(V3 + "/results/TABLE_DATA/v3_heldout.json")); pmb = H["PartialMix"]["v3_band"]; bvr = H["Bool-V3"]["v3_rule"]
S = {G["T"]: "T", G["F"]: "F", G["U"]: "U"}
out = {"bands": {"partialmix": pmb, "boolv3": [bvr["lo"], bvr["hi"]]}, "decisions": {}}
for i in sorted(G["READY"]):
    out["decisions"][str(i)] = {"partialmix": {c: S[v] for c, v in G["DEC"](i, *pmb).items()}, "boolv3": {c: S[v] for c, v in G["DEC"](i, bvr["lo"], bvr["hi"]).items()}}
json.dump(out, open(G["OV"] + "/leaf_decisions_v3.json", "w")); print(len(out["decisions"]), "images")
