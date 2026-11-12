"""E42b — caption accuracy/coverage trade-off (E42 protocol, verbatim metric code) for caption runs that have
no E42 record yet (deployed v4.2.7 gx23c8 etc.). Writes NEW dirs $GROUND_RESULTS/E42b/... (R2)."""
import glob, hashlib, json, os, re, sys, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.eval.chair import extract_coco_objects
from ground.eval.harness import git_state
R = Path(os.environ["GROUND_RESULTS"]); t0 = time.time()
REFUSE = re.compile(r"^\s*(i('m| am) (sorry|unable)|i cannot|i can't|sorry|unable to)", re.I)
def analyse(rows):
    n = len(rows); tp = fp = fn = 0; L = S = M = K = 0; ref = 0
    for r in rows:
        cap = r.get("caption", "") or ""; gold = set(r.get("gold_objects", []))
        objs = extract_coco_objects(cap); c = objs & gold
        tp += len(c); fp += len(objs - gold); fn += len(gold - objs)
        L += len(cap.split()); S += max(1, len(re.findall(r"[.!?]+", cap))); M += len(objs); K += len(c)
        ref += bool(REFUSE.match(cap)) or len(cap.split()) < 3
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return {"n": n, "object_precision": prec, "object_recall": rec, "object_f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "words_per_caption": L / n, "sentences_per_caption": S / n, "object_mentions_per_caption": M / n,
            "correct_objects_per_caption": K / n, "refusal_rate": ref / n, "tp": tp, "fp": fp, "fn": fn}
have = set()
for f in glob.glob(str(R / "E42*" / "*" / "metrics.json")):
    mm = json.load(open(f))["manifest"]; have.add((mm["model"], mm["seed"]))
done = 0
for p in sorted(glob.glob(str(R / "E*" / "*_captions_n500_s*" / "predictions.jsonl"))):
    p = Path(p)
    if any(t in str(p) for t in ("_superseded", "SMOKE", "DIAG", "_dev")) or not (p.parent / "metrics.json").exists(): continue
    man = json.load(open(p.parent / "metrics.json"))["manifest"]; method, seed = man["model"], man["seed"]
    if (method, seed) in have: continue
    m = analyse([json.loads(l) for l in open(p)])
    out = R / "E42b" / f"E42b_{method}_tradeoff_n{m['n']}_s{seed}"; out.mkdir(parents=True, exist_ok=True)
    manifest = {"run_id": out.name, "exp": "E42b", "model": method, "benchmark": "tradeoff", "n": m["n"], "seed": seed, "source_run": p.parent.name,
                "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat()}
    blob = json.dumps({"manifest": manifest, "metrics": m}, indent=1)
    (out / "metrics.json").write_text(blob); (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(blob.encode()).hexdigest()[:16])
    have.add((method, seed)); done += 1
    print(f"{out.name}: P {m['object_precision']:.3f} R {m['object_recall']:.3f} words {m['words_per_caption']:.1f} mentions {m['object_mentions_per_caption']:.2f}", flush=True)
print(f"done {done} in {time.time()-t0:.0f}s")
