"""P1 — caption-path determinism / restoration floor (config B). Same checkpoint, same images, no ontology change.
Passes: A forward order, B forward again, C reversed order, D forward with torch deterministic algorithms.
Byte identity between passes separates (i) GPU/kernel nondeterminism (A vs B), (ii) cross-image state carry-over
(A vs C: order dependence), (iii) kernel determinism settings (A vs D). Run once with GROUND_CRD_RESET=0 (deployed)
and once with GROUND_CRD_RESET=1 (per-image CRD mention-state reset)."""
import argparse, json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.recovery.common import *
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default="gx23_s0"); ap.add_argument("--split", default="pilot_det_24"); ap.add_argument("--tokens", type=int, default=160)
ap.add_argument("--variant", required=True); a = ap.parse_args(); t0 = time.time()
from ground.eval.captions import PROMPT
model = load_ground(a.ckpt); gm = model.gm; imgs = DevImages(); ids = splits()[a.split]
def run(order, tag):
    out = {}
    for i in order:
        torch.manual_seed(0); torch.cuda.manual_seed_all(0)
        out[i] = model.generate(imgs(i), PROMPT, max_new_tokens=a.tokens)
    print(f"  pass {tag} done {time.time()-t0:.0f}s", flush=True); return out
A = run(ids, "A"); B = run(ids, "B"); C = run(list(reversed(ids)), "C")
try:
    torch.use_deterministic_algorithms(True, warn_only=True); Dp = run(ids, "D"); det_ok = True
except Exception as e:
    Dp = {}; det_ok = False; print("deterministic pass failed:", repr(e))
def cmp(X, Y):
    same = [X[i] == Y.get(i) for i in ids if i in Y]
    fd = []
    for i in ids:
        if i in Y and X[i] != Y[i]:
            xa, ya = X[i].split(), Y[i].split(); k = next((j for j in range(min(len(xa), len(ya))) if xa[j] != ya[j]), min(len(xa), len(ya))); fd.append(k)
    return {"n": len(same), "identical": sum(same), "identical_rate": sum(same) / max(len(same), 1), "median_first_divergence_word": (sorted(fd)[len(fd) // 2] if fd else None)}
m = {"n_images": len(ids), "crd_reset": os.environ.get("GROUND_CRD_RESET", "0"), "A_vs_B_repeat": cmp(A, B), "A_vs_C_reversed_order": cmp(A, C), "A_vs_D_deterministic_algos": cmp(A, Dp) if det_ok else None, "wall_s": time.time() - t0}
rows = [{"image_id": i, "A": A[i], "B": B[i], "C": C[i], "D": Dp.get(i)} for i in ids]
print(json.dumps(m, indent=1)); write_result("P1_determinism", a.variant, m, extra={"ckpt": a.ckpt, "split": a.split, "max_new_tokens": a.tokens}, rows=rows)
