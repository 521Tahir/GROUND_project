"""Lock the GROUND V5 pre-registration: sha256 of every V5 benchmark file, the analysis script, the decision module, the rule config, the
protocol and the V5 runner scripts -> GROUND_V5/prereg/PREREGISTRATION_HASHES_V5.json, with the git heads of the main repo and the vnext
worktree. Refuses to lock if any model output already exists on the V5 images (evidence or baseline files under ontocontrol/v5)."""
import hashlib, json, os, subprocess, datetime, sys
ROOT = "/home/tahirahmad/GROUND_project"; OV = f"{ROOT}/experiments/ground_vnext_20261010T021748Z/ontocontrol/v5"; WT = f"{ROOT}/experiments/ground_vnext_20261010T021748Z/code/GROUND_project"
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
outputs = [f for f in os.listdir(OV) if f.startswith(("partialmix_incontext", "baselines_", "llm_compiled", "direct_cot", "reason_"))]
outputs += [f for f in os.listdir(f"{OV}/evidence") if f.startswith("v5_")] if os.path.isdir(f"{OV}/evidence") else []
if outputs and "--force" not in sys.argv: sys.exit(f"REFUSED: model outputs already exist on the V5 images: {outputs}")
files = sorted(f"{OV}/{f}" for f in os.listdir(OV) if f.endswith((".json", ".jsonl", ".txt")))
files += [f"{ROOT}/GROUND_V5/prereg/V5_CONFIRMATORY_PROTOCOL.md", f"{ROOT}/GROUND_V5/prereg/v5_rule_config.json", f"{ROOT}/GROUND_V5/code/v5_confirmatory.py",
          f"{ROOT}/GROUND_V5/code/v5_evidence.py", f"{ROOT}/GROUND_V5/code/verify_v5_gold.py", f"{ROOT}/GROUND_V5/code/ground_v5/decide.py",
          f"{ROOT}/GROUND_V4/conformal/conformal.py", f"{ROOT}/GROUND_V3/code/ground_onto/compiler.py", f"{ROOT}/GROUND_V3/code/ground_onto/decide.py",
          f"{ROOT}/GROUND_V3/code/ground_onto/exact_sat.py", f"{ROOT}/GROUND_V3/code/ground_onto/certificate.py", f"{ROOT}/GROUND_V3/code/ground_onto/verify_z3.py"]
files += sorted(f"{WT}/scripts/vnext/{f}" for f in ("build_v5_heldout.py", "oc_v5_evidence.py", "oc_v3_partial.py", "oc_bool_gpu.py", "oc_baselines.py"))
H = {"created_utc": datetime.datetime.utcnow().isoformat() + "Z",
     "git_head_main": subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"]).decode().strip(),
     "git_head_vnext_worktree": subprocess.check_output(["git", "-C", WT, "rev-parse", "HEAD"]).decode().strip(),
     "dirty_paths": [l for l in subprocess.check_output(["git", "-C", ROOT, "status", "--porcelain", "--", "GROUND_V5"]).decode().split("\n") if l],
     "files": {os.path.relpath(p, ROOT): sha(p) for p in files}}
json.dump(H, open(f"{ROOT}/GROUND_V5/prereg/PREREGISTRATION_HASHES_V5.json", "w"), indent=1)
open(f"{OV}/LOCKED", "w").write(H["created_utc"] + " " + H["git_head_main"] + "\n")
print(json.dumps({k: v for k, v in H.items() if k != "files"}, indent=1)); print(len(H["files"]), "files hashed; LOCKED marker written")
