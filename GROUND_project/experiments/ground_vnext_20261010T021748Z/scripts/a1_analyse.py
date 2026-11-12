"""A1 analysis: (i) hallucination-detection AUC for raw margin m, ontology-repaired b = min(m, m(ancestors)), and shuffled-ontology b_s,
with image-clustered bootstrap CIs (2000) of AUC(b) - AUC(m) and AUC(b) - AUC(b_s); (ii) deletion simulation: delete mentions whose belief is
below the cutoff that removes the SAME number of mentions for each belief (matched object-loss budgets 5/10/15/20%); report the number of
hallucinated vs gold mentions removed. CHAIR_s denominators use all captions of the analysis set (593), as each caption's full mention list is present."""
import json, random, statistics as st, sys
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"
R = [json.loads(l) for l in open(f"{W}/runs/A1_ancestor_bound/mentions_with_ancestors.jsonl")]
N_CAPTIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 593
def b(r, w):
    if w == "raw": return r["m"]
    A = r["ancestors"] if w == "repaired" else r["shuffled_ancestors"]
    return min([r["m"]] + list(A.values()))
def auc(rows, w):
    pos = [-b(r, w) for r in rows if r["halluc"]]; neg = [-b(r, w) for r in rows if not r["halluc"]]
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / max(len(pos) * len(neg), 1)
point = {w: auc(R, w) for w in ("raw", "repaired", "shuffled")}
img = {}
for r in R: img.setdefault((r.get("run"), r["image_id"]), []).append(r)
keys = list(img); rng = random.Random(0); d1, d2 = [], []
for _ in range(2000):
    s = [x for k in (keys[rng.randrange(len(keys))] for _ in keys) for x in img[k]]
    a = {w: auc(s, w) for w in ("raw", "repaired", "shuffled")}; d1.append(a["repaired"] - a["raw"]); d2.append(a["repaired"] - a["shuffled"])
ci = lambda d: (sorted(d)[50], sorted(d)[1949])
print("AUC raw %.4f repaired %.4f shuffled %.4f" % (point["raw"], point["repaired"], point["shuffled"]))
print("repaired - raw: %+.4f CI [%+.4f, %+.4f]" % (point["repaired"] - point["raw"], *ci(d1)))
print("repaired - shuffled: %+.4f CI [%+.4f, %+.4f]" % (point["repaired"] - point["shuffled"], *ci(d2)))
nh = sum(r["halluc"] for r in R); print(f"mentions {len(R)} hallucinated {nh}; ancestor bound binds (real) {sum(1 for r in R if r['ancestors'] and min(r['ancestors'].values()) < r['m'])}")
caps = {}
for r in R: caps.setdefault((r.get("run"), r["image_id"]), []).append(r)
base_halluc_caps = sum(1 for v in caps.values() if any(x["halluc"] for x in v))
print(f"base CHAIR_s (analysis set, {N_CAPTIONS} captions) {100*base_halluc_caps/N_CAPTIONS:.1f}; CHAIR_i {100*nh/len(R):.1f}")
out = {"auc": point, "ci_repaired_minus_raw": ci(d1), "ci_repaired_minus_shuffled": ci(d2), "budgets": {}}
for budget in (0.05, 0.10, 0.15, 0.20):
    k = int(round(budget * len(R))); row = {}
    for w in ("raw", "repaired", "shuffled"):
        order = sorted(R, key=lambda r: b(r, w))[:k]; rem = {id(x) for x in order}
        hrem = sum(x["halluc"] for x in order); grem = k - hrem
        cs = sum(1 for v in caps.values() if any(x["halluc"] and id(x) not in rem for x in v))
        row[w] = {"removed": k, "halluc_removed": hrem, "gold_removed": grem, "CHAIR_s": round(100 * cs / N_CAPTIONS, 1), "CHAIR_i": round(100 * (nh - hrem) / max(len(R) - k, 1), 1)}
    out["budgets"][budget] = row
    print(f"budget {int(budget*100)}% ({k} mentions): " + " | ".join(f"{w}: halluc {row[w]['halluc_removed']} gold {row[w]['gold_removed']} CHAIR_s {row[w]['CHAIR_s']} CHAIR_i {row[w]['CHAIR_i']}" for w in row))
json.dump(out, open(f"{W}/runs/A1_ancestor_bound/analysis.json", "w"), indent=1)
