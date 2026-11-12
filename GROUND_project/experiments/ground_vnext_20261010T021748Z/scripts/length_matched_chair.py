"""Diagnostic (not a replacement metric): CHAIR_s / CHAIR_i / object recall on SAVED val2014 captions truncated to the first K words,
identical treatment for every method (K = 80 ~ OPERA's natural mean length; also K = 40 and full). Standard CHAIR stays the headline metric."""
import glob, json, os, re, statistics as st, csv, sys
sys.path.insert(0, "/home/tahirahmad/GROUND_project")
from ground.eval.chair import extract_coco_objects
R = os.environ["GROUND_RESULTS"]; W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"
M = {"Qwen2.5-VL-7B": "E03/E03_qwen2_5_vl_7b", "VCD": "E03/E03_vcd", "OPERA": "E03/E03_opera", "SPIN": "E03/E03_spin", "MR-MKG": "E03/E03_mrmkg", "KG/Ontology-RAG": "E03/E03_kg_rag",
     "Post-hoc verifier": "E03/E03_posthoc_verifier", "ASD/AOD": "E38/E38_aod", "VTI": "E38/E38_vti", "GROUND released (gx23c8)": "E54/E54_ground_gx23c8", "GROUND v4.2.8-rc1": "R2VAL/R2VAL_ground_v428_confonly"}
def cut(t, k): return t if k is None else " ".join(t.split()[:k])
def score(rows, k):
    nh = no = nhi = tp = fn = 0
    for r in rows:
        o = extract_coco_objects(cut(r["caption"], k)); g = set(r["gold_objects"]); h = o - g
        nh += bool(h); no += len(o); nhi += len(h); tp += len(o & g); fn += len(g - o)
    n = len(rows); return 100 * nh / n, 100 * nhi / max(no, 1), 100 * tp / max(tp + fn, 1), no / n
out = []
for name, pre in M.items():
    files = sorted(f for f in glob.glob(f"{R}/{pre}_captions_n500_s[0-4]/predictions.jsonl") if "_superseded" not in f)
    if not files: continue
    for K in (None, 80, 40):
        vals = [score([json.loads(l) for l in open(f)], K) for f in files]
        rec = {"method": name, "words_cap": "full" if K is None else K, "n_seeds": len(files)}
        for i, k in enumerate(("CHAIR_s", "CHAIR_i", "object_recall", "objects_per_caption")): rec[k] = round(st.mean(v[i] for v in vals), 2)
        out.append(rec)
os.makedirs(W + "/results", exist_ok=True)
with open(W + "/results/length_matched_chair.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
for K in ("full", 80, 40):
    print(f"\n--- caption truncated to {K} words ---\n{'method':26s} {'CHAIR_s':>8s} {'CHAIR_i':>8s} {'recall':>7s} {'obj/cap':>7s}")
    for r in sorted([r for r in out if r["words_cap"] == K], key=lambda r: r["CHAIR_s"]): print(f"{r['method']:26s} {r['CHAIR_s']:8.1f} {r['CHAIR_i']:8.1f} {r['object_recall']:7.1f} {r['objects_per_caption']:7.2f}  (n={r['n_seeds']})")
