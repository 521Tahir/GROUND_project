"""E4 — POES training × inference factorial. Arms:
  train-on / infer-off  = deployed (ground_gx23s / gx23c8, eta=0)            [exists]
  train-on / infer-on   = E21 `ground_gx23_poeson` (eta x1, DEV sweep E50)   [exists, v4.2.5 runtime] + new v4.2.7 run with DEV-selected eta
  train-off / infer-off = e4_poesoff_s{0,1,2} with GROUND_POES_ETA=0        [new]
  train-off / infer-on  = e4_poesoff_s{0,1,2} with DEV-selected eta multiplier (untrained log_eta = eta_init 0.05 -> disclosed) [new]
usage: python scripts/naacl/e4_submit.py dev     # DEV sweep of GROUND_POES_ETA in {0.25,0.5,1,2} on presence_dev (n=600) for the train-off ckpts
       python scripts/naacl/e4_submit.py test    # reads the DEV sweep, picks the best multiplier per arm, submits POPE n1000 + captions n500 + certify n200 for both infer settings
"""
import glob, json, os, subprocess, sys, statistics as st
R = os.environ["GROUND_RESULTS"]; CK = os.environ["GROUND_CKPT"]
A = f"GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX={CK}/region_router_v23/region_router.pt GROUND_FUSION=0.7005,0.8221,1.1399 GROUND_CLAIM=0,1,0.5 GROUND_CLAIM_MODE=entity_strict"
B = f"GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX={CK}/region_router_v23/region_router.pt GROUND_FUSION=0.535,0.875,0.077 GROUND_CLAIM=0,1,0.5 GROUND_SCRD=0.3,2,8"
def sub(exp, seed, cmd, prio="P0"):
    # idempotency guard (2026-10-07 incident): never resubmit an evaluation whose results dir already has metrics.json —
    # the harness would overwrite the finished run (R2)
    import re
    m = re.search(r"--method-name (\S+).*--benchmark (\S+)|--method-name (\S+)", cmd)
    if m:
        name = m.group(1) or m.group(3); bench = m.group(2) or ("captions" if "eval.captions" in cmd else ("certify" if "eval.certify" in cmd else None))
        if bench and glob.glob(f"{R}/E4/E4_{name}_{bench}_n*_s{seed}/metrics.json"): print(f"skip (results exist): {name} {bench} s{seed}"); return
    out = subprocess.run([sys.executable, "scripts/gpu_queue.py", "submit", "--config", "configs/e03_ground_train_s0.yaml", "--exp", exp, "--seeds", str(seed), "--priority", prio, "--cmd", cmd], capture_output=True, text=True); print(out.stdout.strip())
mode = sys.argv[1]
ckpts = [s for s in (0, 1, 2) if os.path.exists(f"{CK}/e4_poesoff_s{s}/ground_modules.pt")]
print("train-off checkpoints ready:", ckpts)
if mode == "dev":
    for s in ckpts:
        for eta in ("0.25", "0.5", "1", "2"):
            sub(f"E4d{eta.replace('.','')}s{s}", s, f"{A} GROUND_POES_ETA={eta} python -m ground.eval.harness --model ground:$GROUND_CKPT/e4_poesoff_s{s} --benchmark presence_dev --n 600 --seed {s} --exp E4DEV --method-name ground_e4_poesoff_eta{eta}_dev")
        sub(f"E4d0s{s}", s, f"{A} GROUND_POES_ETA=0 python -m ground.eval.harness --model ground:$GROUND_CKPT/e4_poesoff_s{s} --benchmark presence_dev --n 600 --seed {s} --exp E4DEV --method-name ground_e4_poesoff_eta0_dev")
elif mode == "test":
    acc = {}
    for f in glob.glob(f"{R}/E4DEV/E4DEV_ground_e4_poesoff_eta*_dev_presence_dev_*/metrics.json"):
        d = json.load(open(f)); acc.setdefault(d["manifest"]["model"], []).append(d["metrics"]["accuracy"])
    for k, v in sorted(acc.items()): print(k, f"DEV acc {st.mean(v):.4f} (n={len(v)})")
    best = max((k for k in acc if "eta0_dev" not in k), key=lambda k: st.mean(acc[k]), default=None)
    eta = best.split("eta")[1].split("_")[0] if best else None; print("selected infer-on multiplier (DEV):", eta)
    for s in ckpts:
        for tag, env_eta, name in (("off", "0", "ground_e4_poesoff_inferoff"), ("on", eta, f"ground_e4_poesoff_inferon")):
            if env_eta is None: continue
            sub(f"E4q{tag}{s}", s, f"{A} GROUND_POES_ETA={env_eta} python -m ground.eval.harness --model ground:$GROUND_CKPT/e4_poesoff_s{s} --benchmark pope --n 1000 --seed {s} --exp E4 --method-name {name}")
            sub(f"E4c{tag}{s}", s, f": exclusive_card_profile_cost_marker; {B} GROUND_POES_ETA={env_eta} python -m ground.eval.captions --model ground:$GROUND_CKPT/e4_poesoff_s{s} --n 500 --seed {s} --exp E4 --method-name {name}")
            sub(f"E4z{tag}{s}", s, f"{A} GROUND_POES_ETA={env_eta} python -m ground.eval.certify --model ground:$GROUND_CKPT/e4_poesoff_s{s} --method-name {name} --n 200 --seed {s} --exp E4")
    # POES step statistics (nonzero-step frequency, step norms, energy change) on the train-off checkpoints (E47 protocol)
    for s in ckpts:
        sub(f"E4mw{s}", s, f"{A} GROUND_POES_ETA=1 GROUND_OMP_FASTPATH=0 python scripts/analysis/e47_poes_movement.py --ckpt $GROUND_CKPT/e4_poesoff_s{s} --name ground_e4_poesoff --n 200 --seed {s}")
    # train-on / infer-on under v4.2.7 with the E50 DEV-selected scale (eta x1 was the E21 setting): POPE + captions, seeds 0-2
    for s in (0, 1, 2):
        sub(f"E4ton{s}", s, f"{A} GROUND_POES_ETA=1 python -m ground.eval.harness --model ground:$GROUND_CKPT/gx23_s{s} --benchmark pope --n 1000 --seed {s} --exp E4 --method-name ground_gx23s_poeson")
        sub(f"E4tcn{s}", s, f": exclusive_card_profile_cost_marker; {B} GROUND_POES_ETA=1 python -m ground.eval.captions --model ground:$GROUND_CKPT/gx23_s{s} --n 500 --seed {s} --exp E4 --method-name ground_gx23c8_poeson")
