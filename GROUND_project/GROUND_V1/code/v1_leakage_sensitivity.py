"""W9 leakage sensitivity: TEST accuracy of every aggregation-study row on all questions vs on questions whose image is NOT among the images
byte-identical to OK-VQA train (analysis/okvqa_overlap_ids.json, produced by the SHA-1 image audit). Thresholds unchanged (DEV-fitted).
Reads experiments/predictions/aggregation_*.json (written by v1_aggregation.py); writes results/TABLE_DATA/leakage_sensitivity.json."""
import json
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"
ov = set(json.load(open(V1 + "/analysis/okvqa_overlap_ids.json"))["okvqa_train_overlap_image_ids"]); out = {}
for n in ("o1", "o2", "WordNet", "OpenImages"):
    d = json.load(open(f"{V1}/experiments/predictions/aggregation_{n}.json")); g = d["gold"]; im = d["image_id"]
    keep = [i for i, x in enumerate(im) if x not in ov]; out[n] = {"n_all": len(g), "n_clean": len(keep)}
    for k, p in d.items():
        if k in ("gold", "image_id"): continue
        out[n][k] = {"all": round(100 * sum(a == b for a, b in zip(p, g)) / len(g), 2), "clean": round(100 * sum(p[i] == g[i] for i in keep) / len(keep), 2)}
json.dump(out, open(V1 + "/results/TABLE_DATA/leakage_sensitivity.json", "w"), indent=1)
mx = max(abs(v["all"] - v["clean"]) for n in out for k, v in out[n].items() if isinstance(v, dict))
print({n: {k: v for k, v in r.items() if k in ("n_all", "n_clean")} for n, r in out.items()}, "max |all-clean| =", mx)
