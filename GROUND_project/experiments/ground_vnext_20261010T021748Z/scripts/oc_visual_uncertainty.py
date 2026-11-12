"""OntoControl robustness to visual uncertainty (pre-registered 2026-10-10): TEST accuracy on gold-YES questions stratified by the
area of the LARGEST instance of any true member present (COCO instances_train2014; COCO size bins: small < 32^2, medium < 96^2, large),
plus gold-NO questions as one stratum. Same frozen DEV thresholds as oc_analyse.py (seed-0 leaf file, as in RESULTS_TABLE).
Methods: B1-compiled, B2 LLM-compiled, GROUND-ONTO (fused). Writes ontocontrol/VISUAL_UNCERTAINTY.json."""
import json, os, zipfile, collections, io, contextlib
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/ontocontrol"; D = os.environ["GROUND_DATA"]
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z: inst = json.loads(z.read("annotations/instances_train2014.json"))
cat = {c["id"]: c["name"] for c in inst["categories"]}; area = collections.defaultdict(lambda: collections.defaultdict(float))
for a in inst["annotations"]: area[a["image_id"]][cat[a["category_id"]]] = max(area[a["image_id"]][cat[a["category_id"]]], a["area"])
def bin_(q, onto):
    if not q["gold"]: return "gold-no"
    m = max(area[q["image_id"]][c] for c in onto[q["category"]]["members"] if c in area[q["image_id"]])
    return "small" if m < 32 ** 2 else ("medium" if m < 96 ** 2 else "large")
out = {}
for sfx in ("", "_o2"):
    os.environ["OC_SUFFIX"] = sfx; ns = {"__name__": "x"}
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(open(W + "/scripts/oc_analyse.py").read(), "oa", "exec"), ns)
    res, table, U = ns["res"]["user"], ns["table"], ns["U"]; St, gt, tq = res["test"], res["gold_test"], res["test_q"]
    bins = [bin_(q, U) for q in tq]
    for name in ("B1 compiled member list in context (ablation)", "B2 LLM-compiled members + same grounded evidence (VisProg-style)", "GROUND-ONTO (fused)"):
        t = next(r["threshold_dev"] for r in table if r["ontology"] == "user" and r["method"] == name)
        for b in ("small", "medium", "large", "gold-no"):
            idx = [i for i, x in enumerate(bins) if x == b]
            acc = 100 * sum((St[name][i] > t) == gt[i] for i in idx) / max(len(idx), 1)
            out.setdefault("o1" if not sfx else "o2", {}).setdefault(name, {})[b] = {"acc": round(acc, 1), "n": len(idx)}
json.dump(out, open(O + "/VISUAL_UNCERTAINTY.json", "w"), indent=1)
for o, v in out.items():
    for n, r in v.items(): print(o, n[:28].ljust(28), " ".join(f"{b}:{x['acc']}(n={x['n']})" for b, x in r.items()))
