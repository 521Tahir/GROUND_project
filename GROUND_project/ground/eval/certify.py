"""E05 — soundness certification & CCR (Proposition 1, Eq. 19).

For each generation, the deepest OMP layer's per-step (projected point,
top-1 concept) pairs are captured; the generation is CERTIFIED iff every
pair passes the margin-membership condition on the compiled geometry.
Baselines have no manifold/projection: CCR is structurally undefined for
them — that asymmetry is the capability claim, not a scoring choice.

  python -m ground.eval.certify --model ground:$GROUND_CKPT/e07_no_lora_s0 \
      --method-name ground --n 200 --seed 0 --exp E05 [--margin 0.05]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(os.environ.get("GROUND_DATA",
                           "/ceph_data/tahirahmad/GROUND_v2/data"))
RESULTS = Path(os.environ.get("GROUND_RESULTS",
                              "/ceph_data/tahirahmad/GROUND_v2/results"))
PROMPT = "Please describe this image in detail."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)      # must be ground:<ckpt>
    ap.add_argument("--method-name", default="ground")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exp", default="E05")
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--tau-evidence", type=float, default=0.5,
                    help="v4.0: minimum entity-level visual evidence for a certified assertion")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    assert args.model.startswith("ground:"), \
        "certification requires a GROUND checkpoint (baselines have no " \
        "projection to certify — report their CCR as n/a, not 0)"

    import torch
    from .chair import load_chair_annotations
    from ..models.ground_vlm import GroundEval
    from ..modules.certificate import Certificate, ccr, ccr_assertion

    t0 = time.time()
    ann = load_chair_annotations(DATA / "coco", n=args.n, seed=args.seed)
    model = GroundEval(args.model.split(":", 1)[1], device=args.device)
    cert = Certificate(model.gm.manifold, margin=args.margin,
                       tbox=model.gm.tbox)   # v3.7 local exact certificate

    run_id = (f"{args.exp}_{args.method_name}_certify"
              f"_n{len(ann)}_s{args.seed}")
    out_dir = RESULTS / args.exp / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    from PIL import Image
    from .chair import COCO_SYNONYMS
    from .extractor import ConsistencyChecker
    from ..ontology.disjoint import DisjointOracle
    # E32 (reviewer §2): entity-level accumulated consistency of the CERTIFIED assertions and
    # factual accuracy of certified vs uncertified assertions (COCO gold objects), plus coverage
    oracle = DisjointOracle(model.gm.tbox); anc = model.gm.tbox.sub_closure(); names = model.gm.tbox.concepts
    name2coco = {}
    for obj, syns in COCO_SYNONYMS.items():
        for w in [obj] + list(syns):
            name2coco.setdefault(w, obj)
    strict = ConsistencyChecker(model.gm.tbox, strict=True)
    def entity_consistent(cids):
        """all pairwise assertions on one entity are jointly satisfiable: no Disj*(a,b) and no
        a ⊑* b conflict with a declared-disjoint ancestor (EL⊥ closure via the oracle)."""
        cs = sorted(set(cids))
        for i, a in enumerate(cs):
            for b in cs[i + 1:]:
                if oracle.is_disjoint(a, b):
                    return False
        return True
    e32 = {"groups": 0, "groups_multi": 0, "groups_inconsistent": 0, "gens_local_ok_entity_bad": 0,
           "cert_checkable": 0, "cert_factual_ok": 0, "uncert_checkable": 0, "uncert_factual_ok": 0,
           "mentions": 0, "certified_assertions": 0}
    zf = zipfile.ZipFile(DATA / "coco" / "val2014.zip")
    flags, step_rates, per_assert = [], [], []
    cov = {"n_resp": 0, "n_ext_nonempty": 0, "n_assert": 0, "n_assert_linked": 0, "n_elig": 0, "n_local_pass": 0, "n_joint": 0, "n_joint_elig": 0, "n_symbolic_fail": 0}
    with open(out_dir / "predictions.jsonl", "w") as f:
        for i, a in enumerate(ann):
            img = Image.open(io.BytesIO(
                zf.read(f"val2014/{a['file_name']}"))).convert("RGB")
            if hasattr(model, "set_image_key"):            # E37 oracle-ABox diagnostics (additive)
                model.set_image_key(str(a["image_id"]))
            model.gm._ctx["capture_cert"] = True
            model.gm._ctx["cert_pairs"] = []
            try:
                cap = model.generate(img, PROMPT,
                                     max_new_tokens=args.max_new_tokens)
            except Exception:
                cap = ""
            pairs = model.gm._ctx.get("cert_pairs", [])
            # v4.0: (x, cid[, ê]) — visual evidence ê ≥ --tau-evidence is the
            # certificate's second condition when an ABox produced it
            per_step = []
            for pr in pairs:
                x, c = pr[0], pr[1]; ev = pr[2] if len(pr) > 2 else None
                ok = cert.certify_point(x.to(args.device), c)
                if ok and ev is not None and ev < args.tau_evidence:
                    ok = False
                per_step.append(bool(ok))
            certified = bool(per_step) and all(per_step)
            # E57 (2026-10-05, additive): verification-coverage diagnostics per generation (Eq. 16/17 of the paper).
            # extracted = completed assertions (cert_pairs); linked = assertion carries an entity scope (mid not None);
            # eligible c_Y = nonempty AND every assertion linked; joint = eligible AND all local checks pass AND the
            # accumulated per-entity assertion sets are jointly satisfiable under the T-Box (pairwise oracle on ALL
            # assertions of each entity, not only the certified ones).
            n_ext = len(pairs); n_linked = sum(1 for pr in pairs if len(pr) > 3 and pr[3] is not None)
            eligible = n_ext > 0 and n_linked == n_ext
            all_groups = {}
            for pr in pairs:
                all_groups.setdefault(pr[3] if len(pr) > 3 else None, []).append(int(pr[1]))
            symbolic_ok = all(entity_consistent(c) for m_, c in all_groups.items() if m_ is not None)
            joint = bool(eligible and certified and symbolic_ok)
            cov["n_resp"] += 1; cov["n_ext_nonempty"] += int(n_ext > 0); cov["n_assert"] += n_ext; cov["n_assert_linked"] += n_linked
            cov["n_elig"] += int(eligible); cov["n_local_pass"] += sum(per_step); cov["n_joint"] += int(joint)
            cov["n_joint_elig"] += int(joint and eligible); cov["n_symbolic_fail"] += int(not symbolic_ok)
            # E32 accumulated entity-level check on the locally certified assertions
            groups = {}
            for pr, ok in zip(pairs, per_step):
                if not ok:
                    continue
                mid = pr[3] if len(pr) > 3 else None
                groups.setdefault(mid, []).append(int(pr[1]))
            bad = 0
            for mid, cids in groups.items():
                e32["groups"] += 1
                if len(set(cids)) > 1:
                    e32["groups_multi"] += 1
                    if not entity_consistent(cids):
                        e32["groups_inconsistent"] += 1; bad += 1
            if certified and bad:
                e32["gens_local_ok_entity_bad"] += 1
            gold = set(a.get("gold_objects", []))
            for pr, ok in zip(pairs, per_step):
                coco = name2coco.get(names[int(pr[1])])
                if coco is None:
                    continue
                key = "cert" if ok else "uncert"
                e32[f"{key}_checkable"] += 1; e32[f"{key}_factual_ok"] += int(coco in gold)
            e32["mentions"] += len(strict.matcher.find(__import__("ground.eval.extractor", fromlist=["_norm_words"])._norm_words(cap)))
            e32["certified_assertions"] += sum(per_step)
            flags.append(certified)
            step_rates.append(sum(per_step) / max(len(per_step), 1))
            per_assert.append(per_step)
            f.write(json.dumps({
                "image_id": a["image_id"], "caption": cap,
                "n_steps": len(per_step), "certified": certified,
                "step_pass_rate": step_rates[-1],
                "n_assertions": n_ext, "n_linked": n_linked, "eligible": eligible, "local_pass": int(sum(per_step)),
                "symbolic_consistent": symbolic_ok, "joint_pass": joint},
                ensure_ascii=False) + "\n")
            if (i + 1) % 25 == 0:
                print(f"  {i+1}/{len(ann)} ({time.time()-t0:.0f}s) "
                      f"CCR so far {ccr(flags):.3f}", flush=True)

    metrics = {"ccr": ccr(flags),
               "ccr_assertion": ccr_assertion(per_assert),
               # E32 additive metrics (HARNESS_CHANGELOG 2026-09-30); roles are NOT part of the certificate
               "e32_entity_groups": e32["groups"], "e32_entity_groups_multi": e32["groups_multi"],
               "e32_entity_groups_inconsistent": e32["groups_inconsistent"],
               "e32_entity_consistency_rate": 1 - e32["groups_inconsistent"] / max(e32["groups_multi"], 1),
               "e32_gens_locally_certified_but_entity_inconsistent": e32["gens_local_ok_entity_bad"],
               "e32_factual_acc_certified": e32["cert_factual_ok"] / max(e32["cert_checkable"], 1),
               "e32_factual_acc_uncertified": e32["uncert_factual_ok"] / max(e32["uncert_checkable"], 1),
               "e32_n_checkable_certified": e32["cert_checkable"], "e32_n_checkable_uncertified": e32["uncert_checkable"],
               "e32_certificate_coverage_of_mentions": e32["certified_assertions"] / max(e32["mentions"], 1),
               "e32_roles_certified": False,
               # E57 verification-coverage diagnostics (additive; see HARNESS_CHANGELOG 2026-10-05)
               "e57_c_ext": cov["n_ext_nonempty"] / max(cov["n_resp"], 1), "e57_c_link": cov["n_assert_linked"] / max(cov["n_assert"], 1),
               "e57_c_elig": cov["n_elig"] / max(cov["n_resp"], 1), "e57_p_local": cov["n_local_pass"] / max(cov["n_assert"], 1),
               "e57_p_joint_given_elig": (cov["n_joint_elig"] / cov["n_elig"]) if cov["n_elig"] else None, "e57_p_joint_all": cov["n_joint"] / max(cov["n_resp"], 1),
               "e57_counts": cov,
               "n_assertions": sum(len(p) for p in per_assert),
               "mean_step_pass_rate": sum(step_rates) / max(len(step_rates), 1),
               "margin": args.margin, "tau_evidence": args.tau_evidence, "n": len(ann)}
    manifest = {
        "run_id": run_id, "exp": args.exp, "model": args.method_name,
        "model_source": args.model, "benchmark": "certify",
        "n": len(ann), "seed": args.seed, "margin": args.margin,
        "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
        "ground_env": {k_: v_ for k_, v_ in os.environ.items() if k_.startswith("GROUND_")},
        "wall_s": time.time() - t0,
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "?"),
    }
    blob = json.dumps({"manifest": manifest, "metrics": metrics}, indent=1)
    (out_dir / "metrics.json").write_text(blob)
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    (out_dir / "metrics.sha").write_text(
        hashlib.sha256(blob.encode()).hexdigest()[:16])
    print(json.dumps(metrics, indent=1))
    print(f"→ {out_dir}")


if __name__ == "__main__":
    main()
