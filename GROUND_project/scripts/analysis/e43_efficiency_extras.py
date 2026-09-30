"""E43 — efficiency additions (reviewer §8): trainable-parameter count of the deployed GROUND-X
modules (from the saved checkpoint), Stage-1 / Stage-2 training wall-clock and GPU-hours (from the
queue records and job logs of the deployed seeds), and the per-module inference overhead already
measured in E11 (attribution rows), collected into one JSON.
"""
import glob, hashlib, json, os, re, sys, time
from datetime import datetime, timezone
from pathlib import Path
import torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.eval.harness import git_state
R = Path(os.environ["GROUND_RESULTS"]); C = Path(os.environ["GROUND_CKPT"]); Q = Path(os.environ["GROUND_QUEUE"]); L = Path(os.environ["GROUND_LOGS"]); t0 = time.time()
blob = torch.load(C / "gx23_s0" / "ground_modules.pt", map_location="cpu", weights_only=False)
def count(sd): return sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
params = {k: count(v) for k, v in blob.items() if isinstance(v, dict) and v and all(hasattr(x, "numel") for x in v.values())}
# what is trained vs fitted offline vs frozen at Stage 2 (METHODOLOGY §9.2): manifold frozen (E_f=1, 1 epoch);
# signatures fitted offline after training; omp = router (A,B,b,b_null) + projection (W_E, LN, W_H) + log_eta; agca/vis_router trained
omp_sd = blob.get("omp", {})
omp_detail = {}
for k, v in omp_sd.items():
    grp = "router_anchor_delta" if k.startswith("router.") else ("projection" if any(s in k for s in ("proj", "x_norm", "w_e", "w_h", "to_")) else "other")
    omp_detail[k] = [list(v.shape), v.numel()]
def grp(k):
    if k.startswith("manifold."): return "manifold (frozen in Stage 2, E_f = epochs)"
    if k.startswith("router."): return "router: anchored low-rank delta A,B + bias + null logit"
    if k.split(".")[0] in ("w_e", "x_norm", "w_h"): return "projection P: W_E, LN, W_H"
    if k.split(".")[0] in ("w_b", "w_g"): return "write-back matrices (allocated, unused under steer=pullback)"
    return "scalars (log_eta, caoc/soc gates, gate stats)"
omp_groups = {}
for k, v in omp_sd.items(): omp_groups[grp(k)] = omp_groups.get(grp(k), 0) + v.numel()
trained = {"router": omp_groups.get("router: anchored low-rank delta A,B + bias + null logit", 0),
           "projection": omp_groups.get("projection P: W_E, LN, W_H", 0),
           "scalars": omp_groups.get("scalars (log_eta, caoc/soc gates, gate stats)", 0),
           "agca": params.get("agca", 0), "vis_router": params.get("vis_router", 0)}
frozen_or_offline = {"manifold (frozen in Stage 2)": params.get("manifold", 0), "signatures (fitted offline after Stage 2)": params.get("signatures", 0),
                     "write-back matrices w_b,w_g (allocated, no gradient path under steer=pullback)": omp_groups.get("write-back matrices (allocated, unused under steer=pullback)", 0)}
trained_total = sum(trained.values())
# training cost from queue records / logs (deployed seeds)
def job_time(prefix):
    out = {}
    for p in glob.glob(str(Q / "done" / f"{prefix}*.json")):
        d = json.load(open(p)); rid = d["run_id"]; log = L / f"{rid}.log"
        started = None
        if log.exists():
            m = re.search(r"@ (\S+) =====", log.read_text(errors="ignore")[:500])
            if m: started = m.group(1)
            m2 = re.findall(r"(\d+)s\n", log.read_text(errors="ignore")[-4000:])
        st = datetime.fromisoformat(started) if started else datetime.fromisoformat(d["submitted_at"])
        fin = datetime.fromisoformat(d["finished_at"]); out[rid] = {"wall_h": (fin - st).total_seconds() / 3600, "gpu": d.get("gpu"), "started": started, "finished": d["finished_at"]}
    return out
stage2 = job_time("GX23s"); stage1 = job_time("S1v23")
metrics = {"trainable_params_stage2": trained, "trainable_total": trained_total, "trainable_total_M": trained_total / 1e6,
           "frozen_or_offline_params": frozen_or_offline, "backbone_params_B": 8.29, "omp_param_detail": omp_detail, "omp_groups": omp_groups,
           "stage2_training_wall_h_per_seed": {k: round(v["wall_h"], 2) for k, v in stage2.items()},
           "stage2_training_gpu_hours_total": round(sum(v["wall_h"] for v in stage2.values()), 2),
           "stage1_training_wall_h_per_seed": {k: round(v["wall_h"], 2) for k, v in stage1.items()},
           "note": "one A6000 per job, bf16, batch 4x16 grad-accum, 12,025 samples, 1 epoch; cards shared with other jobs at times (wall-clock upper bound)",
           "e11_attribution_source": "E11 rows ground_gx23_fastpath{0,1,2}, GROUND_EVAL_DISABLE={crd,'crd,omp'} (Table XI)"}
out = R / "E43" / "E43_efficiency_extras_s0"; out.mkdir(parents=True, exist_ok=True)
man = {"run_id": out.name, "exp": "E43", "model": "analysis_efficiency_extras", "benchmark": "cost", "seed": 0, "n": 1, "git": git_state(Path(os.environ["GROUND_ROOT"])),
       "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0}
js = json.dumps({"manifest": man, "metrics": metrics}, indent=1)
(out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
print(json.dumps({k: v for k, v in metrics.items() if k != "omp_param_detail"}, indent=1)); print({k: v[1] for k, v in omp_detail.items()})
