"""W2 8.2(4)/8.4: selective second-source verification. Default evidence = DEV-calibrated MLLM-only leaf probability (A1, threshold tau1).
For a query, if any compiled leaf has |p1(c) - tau1| <= delta (uncertain), the detector is run on that image (one OWLv2 pass, all leaves) and the
query is answered with the two-source A4 rule (threshold tau4); otherwise the A1 answer stands. delta is chosen on DEV as the smallest value whose
DEV accuracy is within 0.1 points of always using A4 (pre-declared rule); TEST is scored once at that delta. The full TEST curve over the delta grid
is also reported (descriptive). Cost = fraction of images on which the detector is run (an image is counted once even if several of its
questions are uncertain). Writes results/TABLE_DATA/selective.json."""
import json, os
import numpy as np
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"
exec(open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0])
src = open(V1 + "/code/v1_name_intervention.py").read(); exec(src[src.index("def fit_tau"):src.index("OUT = {}")])
GRID = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0]
OUT = {}
for sfx, name in (("", "o1"), ("_o2", "o2"), ("_wn", "WordNet"), ("_oi", "OpenImages")):
    U = json.load(open(f"{O}/user_ontology{sfx}.json")); mem = lambda q: U[q["category"]]["members"]
    qd = [q for q in (json.loads(l) for l in open(f"{O}/dev_user{sfx}.jsonl")) if q["image_id"] in LF and q["image_id"] in OW]
    qt = [q for q in (json.loads(l) for l in open(f"{O}/test_user{sfx}.jsonl")) if q["image_id"] in LF and q["image_id"] in OW]
    p1 = lambda q: [prob(CAL1, feat1, q["image_id"], c) for c in mem(q)]; p4 = lambda q: max(prob(CAL2, feat2, q["image_id"], c) for c in mem(q))
    t1 = fit_tau([max(p1(q)) for q in qd], [q["gold"] for q in qd]); t4 = fit_tau([p4(q) for q in qd], [q["gold"] for q in qd])
    def run(qs, d):
        P1 = [p1(q) for q in qs]; unc = [any(abs(x - t1) <= d for x in P) for P in P1]
        pred = [(p4(q) > t4) if u else (max(P) > t1) for q, P, u in zip(qs, P1, unc)]
        acc_ = 100 * np.mean([a == q["gold"] for a, q in zip(pred, qs)])
        imgs = {q["image_id"] for q in qs}; det = {q["image_id"] for q, u in zip(qs, unc) if u}
        return acc_, 100 * len(det) / len(imgs), 100 * np.mean(unc)
    full_dev = 100 * np.mean([(p4(q) > t4) == q["gold"] for q in qd]); dev = {d: run(qd, d) for d in GRID}
    dsel = next(d for d in GRID if dev[d][0] >= full_dev - 0.1)
    test = {d: run(qt, d) for d in GRID}
    OUT[name] = {"tau1": t1, "tau4": t4, "dev_acc_always_A4": full_dev, "selected_delta": dsel,
                 "test_at_selected": {"acc": test[dsel][0], "images_with_detector_pct": test[dsel][1], "questions_uncertain_pct": test[dsel][2]},
                 "test_A1_only": 100 * np.mean([(max(p1(q)) > t1) == q["gold"] for q in qt]),
                 "test_always_A4": 100 * np.mean([(p4(q) > t4) == q["gold"] for q in qt]),
                 "curve_test": {str(d): {"acc": v[0], "images_with_detector_pct": v[1], "questions_uncertain_pct": v[2]} for d, v in test.items()},
                 "curve_dev": {str(d): {"acc": v[0], "images_with_detector_pct": v[1]} for d, v in dev.items()}}
json.dump(OUT, open(V1 + "/results/TABLE_DATA/selective.json", "w"), indent=1)
for n, r in OUT.items():
    s = r["test_at_selected"]
    print(f"{n:11s} delta*={r['selected_delta']} TEST acc {s['acc']:.2f} (A1-only {r['test_A1_only']:.2f}, always-A4 {r['test_always_A4']:.2f}); detector on {s['images_with_detector_pct']:.0f}% of images, {s['questions_uncertain_pct']:.0f}% of questions uncertain")
