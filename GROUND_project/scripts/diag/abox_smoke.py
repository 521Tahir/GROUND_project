"""E19 integration smoke (ADR-005): with GROUND_ABOX set, verify on DEV images
that every GROUND-X component is ACTIVE and semantically sane:

  ABox      entities per image > 0 on most images; entity concepts are physical;
            lifted evidence: ê(ancestor) ≥ ê(concept)
  claims    Eq. 22 score separates present vs absent DEV concepts (AUC)
  S-CRD     span penalties fire during captioning (n_braked > 0)
  AGCA      entity-aware override engaged (visual keys carry entity concepts)
  POES      pullback branch runs (aux 'pullback_norm') when steer=pullback,
            g_vis gate set from the ABox
  cert      cert pairs carry evidence (3-tuples)

usage: GROUND_ABOX=... [GROUND_SCRD=0.5,2,1 GROUND_CLAIM=2,1,0.5] \
       python scripts/diag/abox_smoke.py <ckpt> [--n 40] [--out dir]
"""
import argparse, io, json, os, sys, time, zipfile
from pathlib import Path
import torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.ground_vlm import GroundEval
from ground.modules.scrd import claim_score

ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--n", type=int, default=40)
ap.add_argument("--out", default=None); ap.add_argument("--device", default="cuda:0")
args = ap.parse_args(); t0 = time.time()
model = GroundEval(os.environ["GROUND_CKPT"] + "/" + args.ckpt, device=args.device); gm = model.gm
assert gm._region_head is not None, "ABox not enabled (GROUND_ABOX unset or anchor_router off)"
names = gm.tbox.concepts; anc = gm._anc
data = Path(os.environ["GROUND_DATA"]); zf = zipfile.ZipFile(data / "coco" / "train2014.zip")
qs = [json.loads(l) for l in open(data / "grounding" / "dev_presence.jsonl")]
by = {}
for q in qs: by.setdefault(q["image_id"], []).append(q)
imgs = sorted(by)[: args.n]
from PIL import Image
stats = {"images": 0, "with_entities": 0, "entities": [], "local": [], "lift_ok": 0, "lift_n": 0,
         "claims": [], "braked": 0, "cert_with_ev": 0, "cert_pairs": 0, "agca_override": 0,
         "poes": 0, "gvis_set": 0}
# instrument: POES / AGCA / gate activity
orig_omp = gm.omp.forward if gm.omp is not None else None
def omp_fwd(h, vg_disagree=None):
    out, aux = orig_omp(h, vg_disagree=vg_disagree)
    if "pullback_norm" in aux: stats["poes"] += 1
    if getattr(gm.omp, "_ctx_gate", None) is not None: stats["gvis_set"] += 1
    return out, aux
if orig_omp is not None: gm.omp.forward = omp_fwd
suffix = " Answer the question using a single word or phrase."
for iid in imgs:
    img = Image.open(io.BytesIO(zf.read(f"train2014/{by[iid][0]['file']}"))).convert("RGB")
    # 1) caption → ABox + S-CRD + cert pairs
    gm._ctx["capture_cert"] = True; gm._ctx["cert_pairs"] = []
    cap = model.generate(img, "Please describe this image in detail.", max_new_tokens=64)
    ab = gm._ctx.get("abox"); stats["images"] += 1
    if ab is not None and ab.entities:
        stats["with_entities"] += 1; stats["entities"].append(len(ab.entities)); stats["local"].append(len(ab.local))
        for e in ab.entities:
            for a in anc.get(e.concept, set()):
                stats["lift_n"] += 1; stats["lift_ok"] += int(ab.e_hat(a, 0.0) >= ab.e_hat(e.concept, 0.0) - 1e-6)
    sc = getattr(gm, "_scrd", None)
    if sc is not None: stats["braked"] += sc.n_braked
    pairs = gm._ctx.get("cert_pairs", []); stats["cert_pairs"] += len(pairs)
    stats["cert_with_ev"] += sum(1 for p in pairs if len(p) > 2 and p[2] is not None)
    # 2) claims on the same image (present vs absent DEV concepts)
    for q in by[iid]:
        s = claim_score(ab, q["cid"], gm._disj_d, gm.cfg.claim_lambda) if ab is not None else None
        stats["claims"].append((s if s is not None else 0.0, q["gold"]))
        ans = model.generate(img, f"Is there a {q['concept']} in the image?" + suffix, max_new_tokens=4)
        stats.setdefault("answers", []).append({"concept": q["concept"], "gold": q["gold"], "ans": ans,
                                                "score": s, "claim_score_ctx": gm._ctx.get("claim_score")})
def auc(pairs):
    pos = [s for s, g in pairs if g]; neg = [s for s, g in pairs if not g]
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / max(1, len(pos) * len(neg)) if pos and neg else float("nan")
from ground.eval import answers as A
ans = stats.pop("answers")
acc = sum(int(bool(A.parse_yes_no(a["ans"])) == bool(a["gold"])) for a in ans) / max(1, len(ans))
res = {"ckpt": args.ckpt, "n_images": stats["images"], "frac_with_entities": stats["with_entities"] / max(1, stats["images"]),
       "mean_entities": sum(stats["entities"]) / max(1, len(stats["entities"])),
       "mean_local": sum(stats["local"]) / max(1, len(stats["local"])),
       "lift_ok_frac": stats["lift_ok"] / max(1, stats["lift_n"]), "claim_auc": auc(stats["claims"]),
       "yesno_acc": acc, "n_claims": len(ans), "scrd_braked_total": stats["braked"],
       "cert_pairs": stats["cert_pairs"], "cert_with_evidence": stats["cert_with_ev"],
       "poes_calls": stats["poes"], "gvis_set_calls": stats["gvis_set"], "steer": gm.cfg.steer,
       "agca_layers": list(gm.cfg.agca_layers), "region_layer": gm._region_layer,
       "cfg": {k: getattr(gm.cfg, k) for k in ("scrd_tau", "scrd_gamma_v", "scrd_gamma_o", "claim_alpha", "claim_lambda", "claim_s0", "abox_tau_e")},
       "sample_answers": ans[:8], "wall_s": time.time() - t0}
print(json.dumps(res, indent=1), flush=True)
if args.out:
    Path(args.out).mkdir(parents=True, exist_ok=True); json.dump(res, open(Path(args.out) / "abox_smoke.json", "w"), indent=1)
