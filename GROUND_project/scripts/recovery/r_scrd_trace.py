"""P3 — development suppression diagnosis (§5). Captions on a FIXED DEV image list for: deployed config B with the
S-CRD trace (every penalised candidate: token, concept, entity, evidence, conflict, p_before/p_after), the same
checkpoint without S-CRD, and the frozen backbone. Gold objects (CHAIR construction) are attached for OFFLINE analysis only."""
import argparse, json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.recovery.common import *
from ground.eval.captions import PROMPT
from ground.eval.chair import extract_coco_objects, chair_scores
ap = argparse.ArgumentParser(); ap.add_argument("--mode", required=True, choices=["deployed", "noscrd", "backbone", "variant"]); ap.add_argument("--ckpt", default="gx23_s0")
ap.add_argument("--split", default="pilot_captions_120"); ap.add_argument("--tokens", type=int, default=256); ap.add_argument("--variant", required=True); ap.add_argument("--exp", default="P3_scrd_trace")
a = ap.parse_args(); t0 = time.time(); ids = splits()[a.split]; imgs = DevImages(); gold = gold_objects(ids)
if a.mode == "backbone": model = load_backbone(); gm = None
else:
    if a.mode == "noscrd": os.environ.pop("GROUND_SCRD", None)
    model = load_ground(a.ckpt); gm = model.gm
names = gm.tbox.concepts if gm is not None else None
rows, caps, golds, n_ev = [], [], [], 0
for k, i in enumerate(ids):
    if gm is not None: gm._ctx.pop("scrd_trace", None); gm._ctx.pop("scrd_v2_stats", None)
    torch.manual_seed(0)
    cap = model.generate(imgs(i), PROMPT, max_new_tokens=a.tokens)
    tr = list(gm._ctx.get("scrd_trace", [])) if gm is not None else []
    for e in tr:
        e["token_str"] = model.tok.decode([e["tok"]]) if hasattr(model, "tok") else None; e["concept_name"] = names[e["concept"]]
        if e.get("conflicting_concept") is not None: e["conflicting_concept_name"] = names[e["conflicting_concept"]]
    ab = gm._ctx.get("abox") if gm is not None else None
    ents = [{"id": e.id, "concept": names[e.concept], "cells": len(e.cells), "prob": float(e.prob)} for e in (ab.entities if ab is not None else [])]
    objs = sorted(extract_coco_objects(cap)); g = set(gold.get(i, []))
    rows.append({"image_id": i, "caption": cap, "gold_objects": sorted(g), "objects": objs, "hallucinated": sorted(set(objs) - g), "missed": sorted(g - set(objs)), "n_events": len(tr), "entities": ents, "v2_stats": (gm._ctx.get("scrd_v2_stats") if gm is not None else None), "events": tr})
    caps.append(cap); golds.append(g); n_ev += len(tr)
    if (k + 1) % 20 == 0: print(f"  {k+1}/{len(ids)} events={n_ev} {time.time()-t0:.0f}s", flush=True)
tp = sum(len(set(r["objects"]) & set(r["gold_objects"])) for r in rows); fp = sum(len(r["hallucinated"]) for r in rows); fn = sum(len(r["missed"]) for r in rows)
P = tp / max(tp + fp, 1); Rc = tp / max(tp + fn, 1)
m = {**chair_scores(caps, golds), "object_precision": P, "object_recall": Rc, "object_f1": 2 * P * Rc / max(P + Rc, 1e-9), "tp": tp, "fp": fp, "fn": fn,
     "words_per_caption": sum(len(c.split()) for c in caps) / len(caps), "penalty_events": n_ev, "events_per_caption": n_ev / len(ids), "mode": a.mode, "wall_s": time.time() - t0, "split": a.split, "DEV_ONLY": not a.split.startswith("conf"), "CONF_POOL": a.split.startswith("conf")}
print(json.dumps({k: v for k, v in m.items() if k != "events"}, indent=1))
write_result(a.exp, a.variant, m, extra={"ckpt": a.ckpt if gm is not None else "qwen2_5_vl_7b", "max_new_tokens": a.tokens, "prompt": PROMPT}, rows=rows, rows_name="trace.jsonl")
