"""Idempotent: for every finished E2/E9 DEV fusion fit, submit the POPE (n=1000) and AMBER-d (n=3000) evaluations of
that control with GROUND_FUSION = fitted (w_margin, w_evidence, b). The queue dedups by run id."""
import glob, json, os, subprocess, sys
R = os.environ["GROUND_RESULTS"]; CK = os.environ["GROUND_CKPT"]
BASE = f"GROUND_GROUNDING_DIR=grounding_v23 GROUND_POES_ETA=0 GROUND_CLAIM_MODE=entity_strict"
def sub(exp, seed, cmd):
    out = subprocess.run([sys.executable, "scripts/gpu_queue.py", "submit", "--config", "configs/e03_ground_train_s0.yaml", "--exp", exp, "--seeds", str(seed), "--priority", "P0", "--cmd", cmd], capture_output=True, text=True); print(out.stdout.strip())
for f in sorted(glob.glob(f"{R}/E2/E2_fit_*_v427_s*/claim_fusion.json") + glob.glob(f"{R}/E9/E9_fit_llava_v427_s*/claim_fusion.json")):
    d = json.load(open(f))["summary"]; c = d["fused_full_fit"]; coef = f"{c['w_margin']:.4f},{c['w_evidence']:.4f},{c['b']:.4f}"
    name = f.split("/")[-2]; seed = int(name.rsplit("_s", 1)[1]); kind = name.split("_fit_")[1].split("_v427")[0]
    if kind == "notbox":
        env = f"{BASE} GROUND_ABOX={CK}/region_router_v23/region_router.pt GROUND_ABOX_NOLIFT=1 GROUND_CLAIM=0,0,0.5 GROUND_FUSION={coef}"; ck = f"gx23_s{seed}"; m = "ground_gx23s_notbox"; ex = "E2"
    elif kind == "writeback":
        env = f"{BASE} GROUND_ABOX={CK}/region_router_v23/region_router.pt GROUND_CLAIM=0,1,0.5 GROUND_FUSION={coef}"; ck = f"e35_writeback_s{seed}"; m = "ground_e35_writeback_v427"; ex = "E2"
    elif kind == "llava":
        env = f"{BASE} GROUND_ABOX={CK}/region_router_v23_llava_L28/region_router.pt GROUND_CLAIM=0,1,0.5 GROUND_FUSION={coef}"; ck = f"llava_gx23_s{seed}"; m = "ground_llava_gx23s"; ex = "E9"
    else: continue
    print(f"{name}: fused DEV acc {d['fused']['acc']:.4f} (LM-only {d['lm_only']['acc']:.4f}) -> GROUND_FUSION={coef}")
    sub(f"{ex}p{kind}{seed}", seed, f"{env} python -m ground.eval.harness --model ground:$GROUND_CKPT/{ck} --benchmark pope --n 1000 --seed {seed} --exp {ex} --method-name {m}")
    sub(f"{ex}a{kind}{seed}", seed, f"{env} python -m ground.eval.amber --model ground:$GROUND_CKPT/{ck} --method-name {m} --task d --n 3000 --seed {seed} --exp {ex}")
