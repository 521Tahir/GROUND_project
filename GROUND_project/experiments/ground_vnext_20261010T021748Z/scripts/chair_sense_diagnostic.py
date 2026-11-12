"""Diagnostic: share of CHAIR hallucinations that are colour senses of 'orange' (identical rule for every method). Rule (fixed before
looking at any method's numbers): an occurrence of 'orange' counts as COLOUR if the next word is one of a closed colour/connector list or a
noun-like word not in a fruit-context list (slice, slices, juice, peel, fruit, fruits, tree, trees, segment, segments), or if it is followed by
'-colored'/'colored'/'hue'/'tones'. If every occurrence of 'orange' in a caption is a colour sense and orange is not gold, the 'orange'
hallucination is reclassified. Output: standard CHAIR and sense-adjusted CHAIR per method (5 or 3 seeds)."""
import glob, json, os, re, statistics as st, sys, csv
sys.path.insert(0, "/home/tahirahmad/GROUND_project")
from ground.eval.chair import extract_coco_objects
R = os.environ["GROUND_RESULTS"]; W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"
FRUIT_CTX = {"slice", "slices", "juice", "peel", "fruit", "fruits", "tree", "trees", "segment", "segments", "wedge", "wedges", "halves", "half"}
COLOUR_NEXT = {"and", "or", "colored", "coloured", "hue", "hues", "tones", "tone", "color", "colour", "accents", "accent", "stripes", "stripe", "tint", "red", "yellow", "white", "black", "blue", "green", "brown", "pink"}
def orange_is_colour(text):
    w = re.findall(r"[a-z]+", text.lower()); occ = [i for i, x in enumerate(w) if x in ("orange", "oranges")]
    if not occ: return False
    for i in occ:
        if w[i] == "oranges": return False
        nxt = w[i + 1] if i + 1 < len(w) else ""
        if nxt in FRUIT_CTX or nxt in ("", "is", "are", "on", "in", "with", "sits", "lies", "placed", "next", "beside"): return False
    return True
M = {"Qwen2.5-VL-7B": "E03/E03_qwen2_5_vl_7b", "VCD": "E03/E03_vcd", "OPERA": "E03/E03_opera", "SPIN": "E03/E03_spin", "MR-MKG": "E03/E03_mrmkg", "KG/Ontology-RAG": "E03/E03_kg_rag",
     "Post-hoc verifier": "E03/E03_posthoc_verifier", "ASD/AOD": "E38/E38_aod", "VTI": "E38/E38_vti", "GROUND released (gx23c8)": "E54/E54_ground_gx23c8", "GROUND v4.2.8-rc1": "R2VAL/R2VAL_ground_v428_confonly"}
out = []
for name, pre in M.items():
    files = sorted(f for f in glob.glob(f"{R}/{pre}_captions_n500_s[0-4]/predictions.jsonl") if "_superseded" not in f)
    std_s, adj_s, std_i, adj_i, share = [], [], [], [], []
    for f in files:
        rows = [json.loads(l) for l in open(f)]; nh = nha = no = noh = noha = orh = tot_h = 0
        for r in rows:
            o = extract_coco_objects(r["caption"]); g = set(r["gold_objects"]); h = o - g
            ha = {x for x in h if not (x == "orange" and orange_is_colour(r["caption"]))}
            nh += bool(h); nha += bool(ha); no += len(o); noh += len(h); noha += len(ha); orh += ("orange" in h and "orange" not in ha); tot_h += len(h)
        n = len(rows); std_s.append(100 * nh / n); adj_s.append(100 * nha / n); std_i.append(100 * noh / max(no, 1)); adj_i.append(100 * noha / max(no - (noh - noha), 1)); share.append(100 * orh / max(tot_h, 1))
    if files: out.append({"method": name, "n_seeds": len(files), "CHAIR_s": round(st.mean(std_s), 1), "CHAIR_s_sense": round(st.mean(adj_s), 1), "CHAIR_i": round(st.mean(std_i), 1), "CHAIR_i_sense": round(st.mean(adj_i), 1), "pct_halluc_that_are_orange_colour": round(st.mean(share), 1)})
with open(W + "/results/chair_sense_diagnostic.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print(f"{'method':26s} {'CHAIR_s':>7s} {'sense':>6s} {'CHAIR_i':>7s} {'sense':>6s} {'%orange':>8s}")
for r in sorted(out, key=lambda r: r["CHAIR_s_sense"]): print(f"{r['method']:26s} {r['CHAIR_s']:7.1f} {r['CHAIR_s_sense']:6.1f} {r['CHAIR_i']:7.1f} {r['CHAIR_i_sense']:6.1f} {r['pct_halluc_that_are_orange_colour']:8.1f}  (n={r['n_seeds']})")
