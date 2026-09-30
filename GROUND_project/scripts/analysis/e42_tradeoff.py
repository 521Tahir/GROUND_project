"""E42 — accuracy / hallucination / informativeness trade-off from the SAVED captions of every
method (reviewer §8). Per method, mean±std over seeds:
  object precision  = correct COCO-object mentions / all COCO-object mentions (1 − CHAIR_i)
  object recall     = gold objects mentioned / gold objects (CHAIR's gold = instances ∪ caption objects)
  object F1, caption length (words), sentences, #object mentions, #correct objects per caption,
  refusal rate (empty / "cannot" / "unable" / "sorry" openings).
Same extractor and synonym table as CHAIR (ground/eval/chair.py); no new generation.
"""
import glob, hashlib, json, os, re, statistics, sys, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.eval.chair import extract_coco_objects
from ground.eval.harness import git_state
R = Path(os.environ["GROUND_RESULTS"]); t0 = time.time()
REFUSE = re.compile(r"^\s*(i('m| am) (sorry|unable)|i cannot|i can't|sorry|unable to)", re.I)
def analyse(rows):
    n = len(rows); P = Rc = 0; tp = fp = fn = 0; L = S = M = K = 0; ref = 0
    for r in rows:
        cap = r.get("caption", "") or ""; gold = set(r.get("gold_objects", []))
        objs = extract_coco_objects(cap); c = objs & gold
        tp += len(c); fp += len(objs - gold); fn += len(gold - objs)
        L += len(cap.split()); S += max(1, len(re.findall(r"[.!?]+", cap))); M += len(objs); K += len(c)
        ref += bool(REFUSE.match(cap)) or len(cap.split()) < 3
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return {"n": n, "object_precision": prec, "object_recall": rec, "object_f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "words_per_caption": L / n, "sentences_per_caption": S / n, "object_mentions_per_caption": M / n,
            "correct_objects_per_caption": K / n, "refusal_rate": ref / n}
by = defaultdict(dict)
for p in sorted(glob.glob(str(R / "E*" / "*_captions_n500_s*" / "predictions.jsonl"))):
    p = Path(p)
    if any(t in str(p) for t in ("_superseded", "SMOKE", "DIAG", "_dev")) or not (p.parent / "metrics.json").exists(): continue
    man = json.load(open(p.parent / "metrics.json"))["manifest"]; method, seed = man["model"], man["seed"]
    if seed in by[method]: continue
    m = analyse([json.loads(l) for l in open(p)]); by[method][seed] = m
    out = R / "E42" / f"E42_{method}_tradeoff_n{m['n']}_s{seed}"; out.mkdir(parents=True, exist_ok=True)
    manifest = {"run_id": out.name, "exp": "E42", "model": method, "benchmark": "tradeoff", "n": m["n"], "seed": seed, "source_run": p.parent.name,
                "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat()}
    blob = json.dumps({"manifest": manifest, "metrics": m}, indent=1)
    (out / "metrics.json").write_text(blob); (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(blob.encode()).hexdigest()[:16])
keys = ["object_precision", "object_recall", "object_f1", "words_per_caption", "object_mentions_per_caption", "correct_objects_per_caption", "refusal_rate"]
lines = ["E42 caption trade-off (COCO val n=500; mean±std over seeds)", f"{'method':30s}" + "".join(f"{k:>26s}" for k in keys)]
for method in sorted(by):
    ms = list(by[method].values()); row = f"{method:30s}"
    for k in keys:
        v = [x[k] for x in ms]; row += f"{statistics.mean(v):>18.3f}±{(statistics.pstdev(v) if len(v)>1 else 0):.3f}({len(v)})"
    lines.append(row)
Path("reports/stats/e42").mkdir(parents=True, exist_ok=True); Path("reports/stats/e42/summary.txt").write_text("\n".join(lines)); print("\n".join(lines))
