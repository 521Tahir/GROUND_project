"""E44 — OCR-in / OCR-held / OVC rescoring of every saved caption run with the strict extractor
(HARNESS_CHANGELOG 2026-09-30) against the DEPLOYED ontology split (ontology_v23c). One derived
run dir per (method, seed); no new generation."""
import glob, hashlib, json, os, statistics, sys, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.ontology.store import TBox
from ground.eval.extractor import ConsistencyChecker, ocr_ovc
from ground.eval.harness import git_state
R = Path(os.environ["GROUND_RESULTS"]); D = Path(os.environ["GROUND_DATA"]); C = Path(os.environ["GROUND_CKPT"]); t0 = time.time()
TRAIN = C / "geometry_v23_s0" / "tbox_train_pruned.json"; HELD = D / "ontology_v23c" / "tbox_held.json"
chk_in, chk_held = ConsistencyChecker(TBox.load(TRAIN), strict=True), ConsistencyChecker(TBox.load(HELD), strict=True)
by = defaultdict(dict)
for p in sorted(glob.glob(str(R / "E*" / "*_captions_n500_s*" / "predictions.jsonl"))):
    p = Path(p)
    if any(t in str(p) for t in ("_superseded", "SMOKE", "DIAG", "_dev")) or not (p.parent / "metrics.json").exists(): continue
    man = json.load(open(p.parent / "metrics.json"))["manifest"]; method, seed = man["model"], man["seed"]
    if seed in by[method]: continue
    caps = [json.loads(l).get("caption", "") for l in open(p)]
    a, b = ocr_ovc(caps, chk_in), ocr_ovc(caps, chk_held)
    m = {"n": len(caps), "ocr_in": a["ocr"], "ovc_in": a["ovc"], "assertions_per_gen_in": a["assertions_per_gen"],
         "ocr_held": b["ocr"], "ovc_held": b["ovc"], "assertions_per_gen_held": b["assertions_per_gen"], "extractor": "strict", "source_run": p.parent.name}
    by[method][seed] = m
    out = R / "E44" / f"E44_{method}_ocr2_n{len(caps)}_s{seed}"; out.mkdir(parents=True, exist_ok=True)
    manifest = {"run_id": out.name, "exp": "E44", "model": method, "benchmark": "ocr2", "n": len(caps), "seed": seed, "source_run": p.parent.name,
                "tbox_train": str(TRAIN), "tbox_held": str(HELD), "extractor": "ConsistencyChecker(strict=True)",
                "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat()}
    js = json.dumps({"manifest": manifest, "metrics": m}, indent=1)
    (out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
lines = ["E44 strict-extractor OCR (v23c split), mean±std over seeds", f"{'method':30s}{'OCR_in':>16s}{'OVC_in':>16s}{'assert/gen':>14s}{'OCR_held':>16s}{'OVC_held':>16s}"]
for method in sorted(by):
    ms = list(by[method].values()); f = lambda k, sc=1: f"{statistics.mean(x[k] for x in ms)*sc:.{1 if sc==100 else 3}f}±{(statistics.pstdev([x[k] for x in ms]) if len(ms)>1 else 0)*sc:.{1 if sc==100 else 3}f}({len(ms)})"
    lines.append(f"{method:30s}{f('ocr_in',100):>16s}{f('ovc_in'):>16s}{f('assertions_per_gen_in'):>14s}{f('ocr_held',100):>16s}{f('ovc_held'):>16s}")
Path("reports/stats/e44").mkdir(parents=True, exist_ok=True); Path("reports/stats/e44/summary.txt").write_text("\n".join(lines)); print("\n".join(lines)); print(f"{time.time()-t0:.0f}s")
