"""Image-clustered paired bootstrap for V2 comparisons (captions: CHAIR_s/i, object P/R/F1 recomputed within each
resample; binary: accuracy/precision/recall/F1/yes-rate per subset). Resamples IMAGES (all questions/captions of an image
move together). 2000 resamples, seed 0. Deterministic re-inference is not treated as independent replication."""
import json, random, math, os
from ground.eval.chair import extract_coco_objects
def caption_metrics(rows):
    """rows: list of {caption, gold_objects}"""
    tp = fp = fn = 0; nh = 0; nobj = 0; nobjh = 0
    for r in rows:
        o = extract_coco_objects(r["caption"]); g = set(r["gold_objects"]); h = o - g
        tp += len(o & g); fp += len(h); fn += len(g - o); nh += bool(h); nobj += len(o); nobjh += len(h)
    n = max(len(rows), 1); P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    return {"chair_s": nh / n, "chair_i": nobjh / max(nobj, 1), "object_precision": P, "object_recall": R, "object_f1": 2 * P * R / max(P + R, 1e-9), "objects_per_caption": nobj / n, "words": sum(len(r["caption"].split()) for r in rows) / n}
def binary_metrics(rows):
    """rows: {gold(bool), yes(bool|None)}"""
    tp = sum(1 for r in rows if r["yes"] is True and r["gold"]); fp = sum(1 for r in rows if r["yes"] is True and not r["gold"])
    fn = sum(1 for r in rows if r["yes"] is not True and r["gold"]); tn = sum(1 for r in rows if r["yes"] is not True and not r["gold"])
    n = max(len(rows), 1); P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    out = {"accuracy": (tp + tn) / n, "precision": P, "recall": R, "f1": 2 * P * R / max(P + R, 1e-9), "yes_rate": (tp + fp) / n}
    subs = sorted({r.get("subset") for r in rows if r.get("subset")})
    if len(subs) > 1:
        for sb in subs:
            sub = binary_metrics([{**r, "subset": None} for r in rows if r.get("subset") == sb])
            for k, v in sub.items(): out[f"{sb}_{k}"] = v
    return out
def paired_bootstrap(a_by_img, b_by_img, metric_fn, B=int(os.environ.get("R2_BOOT_B", "2000")), seed=0):
    """a_by_img/b_by_img: dict image_id -> list of rows (same image set). Returns per-metric {delta, ci95, point_a, point_b}."""
    imgs = sorted(set(a_by_img) & set(b_by_img)); rng = random.Random(seed)
    A = metric_fn([r for i in imgs for r in a_by_img[i]]); Bm = metric_fn([r for i in imgs for r in b_by_img[i]])
    deltas = {k: [] for k in A}
    for _ in range(B):
        s = [imgs[rng.randrange(len(imgs))] for _ in imgs]
        ma = metric_fn([r for i in s for r in a_by_img[i]]); mb = metric_fn([r for i in s for r in b_by_img[i]])
        for k in A: deltas[k].append(mb[k] - ma[k])
    out = {}
    for k in A:
        d = sorted(deltas[k]); lo, hi = d[int(0.025 * B)], d[int(0.975 * B) - 1]
        out[k] = {"a": A[k], "b": Bm[k], "delta_b_minus_a": Bm[k] - A[k], "ci95": [lo, hi], "n_images": len(imgs), "resamples": B, "sig": not (lo <= 0 <= hi)}
    return out
def load_caption_rows(path, key="image_id"):
    by = {}
    for l in open(path):
        r = json.loads(l); by.setdefault(r[key], []).append({"caption": r["caption"], "gold_objects": r["gold_objects"]})
    return by
