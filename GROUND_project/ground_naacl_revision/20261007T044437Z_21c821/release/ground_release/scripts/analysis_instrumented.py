"""E18/E24 — instrumented re-run of GROUND on the questions its claim path answers, for the
qualitative analysis (Fig. 10) and the quantitative error analysis (Table XIX).

For every test question on which the deployed configuration fires a claim (existence or, when
GROUND_FUSION_ABN is set, abnormality), GROUND is re-run with the SAME frozen configuration and
the decision is recorded: LM yes/no margin m, claim evidence e, fused P(yes), the answer, the
image ABox (entity concepts, posteriors, boxes) and the ontology facts the decision used
(ancestor chain of the claimed concept; declared-disjointness conflicts with the image's
entities; for abnormality claims the best-supported abnormality concept, its located_in
targets and its subsumption path to "abnormality"). Stored GROUND and backbone predictions
(same seed) give the outcome category: fixed (backbone wrong → GROUND right), broken
(backbone right → GROUND wrong), both right, both wrong. The instrumented answer is checked
against the stored GROUND prediction (reproducibility; reported as `agree_with_stored`).

Nothing here selects or changes any setting; it reads test predictions only to describe them.

usage: <frozen env> python scripts/analysis_instrumented.py --ckpt $GROUND_CKPT/gx23_s0 \
          --bench pope --ground-run E19/E19_ground_gx23_pope_n1000_s0 \
          --backbone-run E02/E02_qwen2_5_vl_7b_pope_n1000_s0 --name gx23_pope
"""
import argparse, hashlib, json, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
import torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.ground_vlm import GroundEval
from ground.eval.datasets import load_benchmark
from ground.eval import answers as A
from ground.eval.harness import git_state
from ground.modules.scrd import abn_score, claim_score
from ground.modules.abox import entity_conflicts, entity_conflict_detail

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--bench", required=True)
ap.add_argument("--ground-run", required=True); ap.add_argument("--backbone-run", required=True)
ap.add_argument("--name", required=True); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--exp", default="E24"); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--outcome-from", default="stored", choices=["stored", "rerun"],
                help="outcome labels from the stored GROUND run (legacy) or from the live re-run answer (v4.2.6 figures)")
args = ap.parse_args(); t0 = time.time()
R = Path(os.environ["GROUND_RESULTS"])


def preds(run):
    return {json.loads(l)["id"]: json.loads(l) for l in open(R / run / "predictions.jsonl")}


G, B = preds(args.ground_run), preds(args.backbone_run)
man = json.load(open(R / args.ground_run / "metrics.json"))["manifest"]
recs = [r for r in load_benchmark(args.bench, man["n"], man["seed"]) if r["id"] in G and r["id"] in B]
model = GroundEval(args.ckpt, device=args.device); gm = model.gm
tb, names = gm.tbox, gm.tbox.concepts
abn_on = bool(gm.cfg.claim_fusion_abn)


def kind_of(q):
    if abn_on and gm._claims.abn_claim(q):
        return "abnormality"
    if gm.cfg.claim_fusion and gm._claims.is_yesno(q) and gm._claims.concepts(q):
        return "existence"
    return None


def chain(c, k=6):
    anc = sorted(gm._anc.get(c, set()), key=lambda a: -len(gm._anc.get(a, set())))
    return [names[a] for a in anc[:k]]


def correct(pred, gold):
    return (A.parse_yes_no(pred) == gold) if isinstance(gold, bool) else \
        A.norm_answer(pred) == A.norm_answer(str(gold))


rows, n_claim = [], 0
for i, r in enumerate(recs):
    q = r["question"]; kind = kind_of(q)
    if kind is None:
        continue
    n_claim += 1
    gm._ctx.pop("claim_p", None); gm._ctx.pop("claim_m", None); gm._ctx.pop("claim_evidence", None)
    ans = model.generate(r["image"], r["prompt"], max_new_tokens=8)
    ab = gm._ctx.get("abox")
    ents = [{"concept": names[e.concept], "prob": round(float(e.prob), 3),
             "bbox": [round(float(x), 3) for x in e.bbox]} for e in (ab.entities if ab else [])]
    row = {"id": r["id"], "question": q, "gold": r["gold"], "kind": kind,
           "backbone": B[r["id"]]["prediction"], "ground_stored": G[r["id"]]["prediction"],
           "ground_rerun": ans, "entities": ents,
           "m": gm._ctx.get("claim_m"), "p_yes": gm._ctx.get("claim_p"),
           "evidence": gm._ctx.get("claim_evidence")}
    if kind == "existence":
        c = gm._claims.concepts(q)[-1]
        row["concept"] = names[c]; row["ancestors"] = chain(c)
        row["e_hat"] = round(float(ab.e_hat(c, 0.0)), 3) if ab else None
        # v4.2.6 (G06): per-entity Eq. (7) raw conflict (∈[0,1]) with the maximising disjoint concept, the legacy
        # summed mass (provenance only) and the claim-fusion contribution λ_c·conflict actually used (claim_detail)
        cd = gm._ctx.get("claim_detail") or {}
        row["claim_lambda"] = cd.get("claim_lambda"); row["claim_raw_conflict"] = cd.get("raw_conflict")
        row["claim_weighted_conflict"] = cd.get("weighted_conflict"); row["claim_conflict_entity"] = cd.get("entity_id")
        row["conflict_reduce"] = cd.get("reduce"); row["claim_mode"] = cd.get("mode")
        # v4.2.7 (G07): witness provenance — support and conflict must refer to the same entity
        row["claim_witness_entity"] = cd.get("witness_entity"); row["claim_witness_q"] = cd.get("witness_q")
        row["claim_witness_conflict"] = cd.get("witness_conflict"); row["claim_evidence_source"] = cd.get("evidence_source")
        row["claim_same_entity"] = cd.get("same_entity"); row["claim_cross_entity_conflicts"] = cd.get("cross_entity_conflicts")
        dets = [(e, entity_conflict_detail(ab, c, e.id, gm._disj_d)) for e in (ab.entities if ab else [])]
        row["disjoint_conflicts"] = [
            {"entity": names[e.concept], "entity_id": e.id, "raw_conflict": round(d.raw, 3), "conflict": round(d.raw, 3),
             "conflicting_concept": names[d.concept] if d.concept is not None else None, "source": d.source,
             "legacy_conflict_mass": round(d.legacy_mass, 3), "n_terms": d.n_terms, "is_witness": e.id == cd.get("witness_entity")}
            for e, d in dets if d.raw > 0]
    else:
        pol, regs = gm._claims.abn_claim(q)
        row["polarity"] = pol; row["regions"] = [names[x] for x in regs]
        if ab is not None:
            if regs:
                want = set(regs); up = set().union(*[gm._anc.get(x, set()) for x in want])
                cands = [c for c in gm._abn["desc"] if any(t in want or (want & gm._anc.get(t, set())) or t in up
                                                              for t in gm._abn["loc"].get(c, ()))]
            else:
                cands = list(gm._abn["desc"])
            if cands:
                best = max(cands, key=lambda c: ab.e_hat(c, 0.0))
                row["best_abnormality"] = names[best]; row["best_e_hat"] = round(float(ab.e_hat(best, 0.0)), 3)
                row["best_located_in"] = sorted(names[t] for t in gm._abn["loc"].get(best, ()))
                row["best_ancestors"] = chain(best); row["n_candidates"] = len(cands)
    g_pred = ans if args.outcome_from == "rerun" else G[r["id"]]["prediction"]
    g_ok, b_ok = correct(g_pred, r["gold"]), correct(B[r["id"]]["prediction"], r["gold"])
    row["outcome"] = {(True, True): "both_right", (True, False): "fixed",
                      (False, True): "broken", (False, False): "both_wrong"}[(g_ok, b_ok)]
    rows.append(row)
    if n_claim % 100 == 0:
        print(f"  {n_claim} claims {time.time()-t0:.0f}s", flush=True)

from collections import Counter
oc = Counter(r["outcome"] for r in rows); kinds = Counter(r["kind"] for r in rows)
agree = sum(A.norm_answer(r["ground_rerun"]) == A.norm_answer(r["ground_stored"]) for r in rows)
metrics = {"n_questions": len(recs), "n_claim": len(rows), "claim_coverage": len(rows) / max(len(recs), 1),
           "by_kind": dict(kinds), "outcomes": dict(oc),
           "net_gain_questions": oc.get("fixed", 0) - oc.get("broken", 0),
           "agree_with_stored": agree / max(len(rows), 1)}
for k in kinds:
    sub = [r for r in rows if r["kind"] == k]
    metrics[f"outcomes_{k}"] = dict(Counter(r["outcome"] for r in sub))
out = R / args.exp / f"{args.exp}_{args.name}_analysis_s{args.seed}"; out.mkdir(parents=True, exist_ok=True)
with open(out / "rows.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r, default=str) + "\n")
manifest = {"run_id": f"{args.exp}_{args.name}_s{args.seed}", "exp": args.exp, "model": f"analysis_{args.name}",
            "model_source": args.ckpt, "benchmark": args.bench, "n": len(recs), "seed": args.seed,
            "ground_run": args.ground_run, "backbone_run": args.backbone_run,
            "git": git_state(Path(__file__).resolve().parents[1]),
            "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
            "ground_env": {k: v for k, v in os.environ.items() if k.startswith("GROUND_")},
            "wall_s": time.time() - t0, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "?")}
blob = json.dumps({"manifest": manifest, "metrics": metrics}, indent=1)
(out / "metrics.json").write_text(blob); (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
(out / "metrics.sha").write_text(hashlib.sha256(blob.encode()).hexdigest()[:16])
print(json.dumps(metrics, indent=1)); print(f"→ {out}")
