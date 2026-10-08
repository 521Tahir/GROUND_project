"""V2 recovery helpers (2026-10-08). Results go to $R2_OUT/results/<exp>/<variant>/ (never into the published tables)."""
import hashlib, io, json, os, subprocess, sys, time, zipfile
from pathlib import Path
OUT = Path(os.environ.get("R2_OUT", "/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z"))
CODE = Path(__file__).resolve().parents[2]
DATA = Path(os.environ["GROUND_DATA"]); CKPT = Path(os.environ["GROUND_CKPT"])
def splits(): return json.load(open(OUT / "splits" / "image_splits.json"))
def coco_files():
    return {json.loads(l)["image_id"]: json.loads(l)["file"] for l in open(DATA / "grounding_v23" / "coco_dev_regions.jsonl")}
class DevImages:
    def __init__(self):
        self.files = coco_files(); self.zf = zipfile.ZipFile(DATA / "coco" / "train2014.zip")
    def __call__(self, image_id):
        from PIL import Image
        return Image.open(io.BytesIO(self.zf.read(f"train2014/{self.files[int(image_id)]}"))).convert("RGB")
def gold_objects(image_ids):
    """CHAIR gold (instances + caption-mentioned objects) for COCO-train DEV images, same construction as ground.eval.chair."""
    from ground.eval.chair import load_chair_annotations
    want = set(int(i) for i in image_ids)
    rows = load_chair_annotations(DATA / "coco", n=10**9, seed=0, split="dev")
    return {r["image_id"]: sorted(r["gold_objects"]) for r in rows if r["image_id"] in want}
def git_sha():
    try: return subprocess.run(["git", "rev-parse", "HEAD"], cwd=CODE, capture_output=True, text=True).stdout.strip()
    except Exception: return "unknown"
def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def env_snapshot(): return {k: v for k, v in os.environ.items() if k.startswith("GROUND_") or k in ("CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG")}
def write_result(exp, variant, metrics, extra=None, rows=None, rows_name="predictions.jsonl"):
    d = OUT / "results" / exp / variant; d.mkdir(parents=True, exist_ok=True)
    man = {"exp": exp, "variant": variant, "code_sha": git_sha(), "code_root": str(CODE), "env": env_snapshot(), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **(extra or {})}
    blob = json.dumps({"manifest": man, "metrics": metrics}, indent=1)
    (d / "metrics.json").write_text(blob); (d / "metrics.sha").write_text(hashlib.sha256(blob.encode()).hexdigest()[:16])
    if rows is not None:
        with open(d / rows_name, "w") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
    print(f"→ {d}", flush=True); return d
def load_ground(ckpt_name, device="cuda:0"):
    sys.path.insert(0, str(CODE))
    from ground.models.ground_vlm import GroundEval
    return GroundEval(str(CKPT / ckpt_name), device=device)
def load_backbone(device="cuda:0"):
    sys.path.insert(0, str(CODE))
    from ground.models.wrapper import VLM
    return VLM("qwen2_5_vl_7b", device=device)
