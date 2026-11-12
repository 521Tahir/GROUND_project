"""E37 — direct evaluation of the image ABox and the router (reviewer §6), on COCO val2014 images
with instance annotations (the CHAIR image set, seed 0, n=500). Uses the FROZEN deployed
configuration (config A env) and the checkpoint given by --ckpt; GPU.

ABox (per image, 80 COCO categories mapped to T-Box concepts):
  * image-level detection of each category from ê(C) at the DEV threshold 0.5: precision, recall,
    F1, ROC-AUC, expected calibration error (10 bins) against instance gold;
  * entity ↔ instance matching (IoU ≥ 0.5, same category or ⊑*): matched entities, false entities,
    missed instances, SPLIT (one instance ↔ ≥2 entities) and MERGE (one entity ↔ ≥2 instances);
  * hierarchy lift: for every gold category present, whether its ancestors receive ê ≥ 0.5.
Router (teacher-forced pass over the backbone's own caption of the image; deepest integrated
layer): at lexicon-mention token positions — top-1 and top-8 accuracy of the routed concept vs the
mentioned concept, mean p_t; at non-mention positions — mean p_t and the fraction routed (p_t > .5),
i.e. abstention behaviour on function words; plus probes on synonyms / multi-token names.
"""
import argparse, hashlib, io, json, os, sys, time, zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.ground_vlm import GroundEval, MENTION_STOPLIST
from ground.eval.chair import load_chair_annotations
from ground.eval.harness import git_state
from ground.train.stage2_mllm import build_mention_trie

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--n", type=int, default=500); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--name", default="ground_gx23"); ap.add_argument("--exp", default="E37"); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--backbone-captions", default="E03/E03_qwen2_5_vl_7b_captions_n500_s0")
a = ap.parse_args(); t0 = time.time()
R = Path(os.environ["GROUND_RESULTS"]); D = Path(os.environ["GROUND_DATA"]); C = Path(os.environ["GROUND_CKPT"])
oracle = json.load(open(C / "oracle_abox_coco_val2014.json")); cats = json.load(open(D / "grounding_v23" / "categories.json"))
cid2cat = {v["cid"]: v["name"] for v in cats.values()}; cat_cids = sorted(cid2cat)
model = GroundEval(a.ckpt, device=a.device); gm = model.gm; anc = gm._anc; names = gm.tbox.concepts
ann = load_chair_annotations(D / "coco", n=a.n, seed=a.seed); zf = zipfile.ZipFile(D / "coco" / "val2014.zip")
bcaps = {json.loads(l)["image_id"]: json.loads(l)["caption"] for l in open(R / a.backbone_captions / "predictions.jsonl")}
from PIL import Image
def iou(b1, b2):
    x0, y0 = max(b1[0], b2[0]), max(b1[1], b2[1]); x1, y1 = min(b1[2], b2[2]), min(b1[3], b2[3])
    i = max(0, x1 - x0) * max(0, y1 - y0); u = (b1[2]-b1[0])*(b1[3]-b1[1]) + (b2[2]-b2[0])*(b2[3]-b2[1]) - i
    return i / max(u, 1e-9)
scores, labels = [], []; ent = defaultdict(int); lift_ok = lift_n = 0
trie = build_mention_trie(model.tok, names, stoplist=MENTION_STOPLIST)
rt = defaultdict(float); rt_n = defaultdict(int); examples = []
out = R / a.exp / f"{a.exp}_{a.name}_grounding_audit_n{a.n}_s{a.seed}"; out.mkdir(parents=True, exist_ok=True)
pairs_f = open(out / "router_pairs.jsonl", "w")      # E52: (mentioned concept, routed top-8) per mention token → confusion matrix offline
last_hs = {}
layers = gm._decoder_layers(); h_handle = layers[-1].register_forward_hook(lambda m, i, o: last_hs.__setitem__("h", (o[0] if isinstance(o, tuple) else o)))
for i, rec in enumerate(ann):
    img = Image.open(io.BytesIO(zf.read(f"val2014/{rec['file_name']}"))).convert("RGB")
    gold_boxes = oracle.get(str(rec["image_id"]), []); gold_cats = {int(b[0]) for b in gold_boxes}
    model.generate(img, "Describe this image in detail.", max_new_tokens=1)          # builds the ABox
    ab = gm._ctx.get("abox")
    if ab is None: continue
    # (1) image-level detection + calibration
    for c in cat_cids:
        scores.append(float(ab.e_hat(c, 0.0))); labels.append(int(c in gold_cats))
    # (2) entity/instance matching
    ents = [(e.concept, e.bbox) for e in ab.entities]
    m_e = defaultdict(list); m_g = defaultdict(list); c_e = defaultdict(list); c_g = defaultdict(list)
    for k, (ec, eb) in enumerate(ents):
        cx, cy = (eb[0] + eb[2]) / 2, (eb[1] + eb[3]) / 2
        for j, gb in enumerate(gold_boxes):
            gc = int(gb[0]); compat = (ec == gc or gc in anc.get(ec, set()) or ec in anc.get(gc, set()))
            if not compat: continue
            if iou(eb, gb[1:]) >= 0.5: m_e[k].append(j); m_g[j].append(k)
            if gb[1] <= cx <= gb[3] and gb[2] <= cy <= gb[4]: c_e[k].append(j); c_g[j].append(k)   # entity centre inside a compatible gold box
    ent["entities_centre_in_gold"] += sum(1 for k in range(len(ents)) if c_e.get(k))
    ent["entities_coco_typed"] += sum(1 for k in range(len(ents)) if ents[k][0] in cid2cat or any(a in cid2cat for a in anc.get(ents[k][0], set())))
    ent["gold_covered_by_centre"] += sum(1 for j in range(len(gold_boxes)) if c_g.get(j))
    ent["gold_with_2plus_entities"] += sum(1 for j in range(len(gold_boxes)) if len(c_g.get(j, [])) >= 2)
    ent["entities"] += len(ents); ent["gold_instances"] += len(gold_boxes)
    ent["matched_entities"] += sum(1 for k in range(len(ents)) if m_e.get(k)); ent["false_entities"] += sum(1 for k in range(len(ents)) if not m_e.get(k) and ents[k][0] in cid2cat)
    ent["missed_instances"] += sum(1 for j in range(len(gold_boxes)) if not m_g.get(j))
    ent["split_instances"] += sum(1 for j in range(len(gold_boxes)) if len(m_g.get(j, [])) >= 2)
    ent["merged_entities"] += sum(1 for k in range(len(ents)) if len(m_e.get(k, [])) >= 2)
    # (3) lift check
    for c in gold_cats:
        if ab.e_hat(c, 0.0) >= 0.5:
            for d in anc.get(c, set()):
                lift_n += 1; lift_ok += ab.e_hat(d, 0.0) >= 0.5
    # (4) router audit on the backbone caption (teacher forced)
    cap = bcaps.get(rec["image_id"])
    if cap:
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Describe this image in detail."}]}, {"role": "assistant", "content": [{"type": "text", "text": cap}]}]
        text = model.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        from qwen_vl_utils import process_vision_info
        imgs, _ = process_vision_info(msgs); inputs = model.processor(text=[text], images=imgs, return_tensors="pt").to(a.device)
        with torch.no_grad():
            gm.set_batch_context(inputs["input_ids"]); gm.backbone(**inputs, use_cache=False)
            _, aux = gm.omp.forward_identity(last_hs["h"])
        ids_all = inputs["input_ids"][0].tolist(); top = aux["ids"][0]; rp = aux.get("route_p"); rp = rp[0] if rp is not None else None
        # caption span = tokens after the prompt; align lexicon mentions with the trie
        mention = {}                               # scan the whole sequence; the prompt has no lexicon words beyond the stoplist
        t = 0
        while t < len(ids_all):
            hit = None
            for seq, cid in trie.get(ids_all[t], ()):
                if ids_all[t:t + len(seq)] == list(seq): hit = (len(seq), cid); break
            if hit:
                for q in range(t, t + hit[0]): mention[q] = hit[1]
                t += hit[0]
            else: t += 1
        # Causal-decoder semantics: the hidden state at position q−1 is the one that EMITS token q, and
        # the router/assertion machinery routes "the concept about to be emitted" (AssertConfirm confirms
        # a routed concept when the NEXT token begins its name). The router is therefore scored at q−1
        # for a mention starting at q; same-position scoring is kept for reference.
        TEMPLATE = {"assistant", "user", "system"}
        for q in range(1, len(ids_all)):
            if int(ids_all[q]) == gm.image_token_id or int(ids_all[q - 1]) == gm.image_token_id: continue
            if q in mention and names[mention[q]] not in TEMPLATE:
                c = mention[q]; k = top[q - 1].tolist(); k_same = top[q].tolist()
                rt["mention_top1"] += k[0] == c; rt["mention_top8"] += c in k; rt_n["mention"] += 1
                rt["mention_top5"] += c in k[:5]
                pairs_f.write(json.dumps({"mention": int(c), "topk": [int(x) for x in k], "first": (q - 1) not in mention, "p": float(rp[q - 1]) if rp is not None else None}) + "\n")
                rt["mention_top1_samepos"] += k_same[0] == c; rt["mention_top8_samepos"] += c in k_same
                if (q - 1) not in mention:                               # first token of the mention
                    rt["first_top1"] += k[0] == c; rt["first_top8"] += c in k; rt_n["first"] += 1
                if rp is not None: rt["mention_p"] += float(rp[q - 1])
                if len(examples) < 40: examples.append({"tok": model.tok.decode([ids_all[q]]), "mention": names[c], "top1_prev": names[k[0]], "top1_same": names[k_same[0]], "p_prev": float(rp[q - 1]) if rp is not None else None})
            elif q not in mention and (q + 1) not in mention:          # positions that neither are nor emit a mention token
                rt_n["nonmention"] += 1
                if rp is not None: rt["nonmention_p"] += float(rp[q]); rt["nonmention_routed"] += float(rp[q]) > 0.5
    if (i + 1) % 50 == 0: print(f"  {i+1}/{len(ann)} ({time.time()-t0:.0f}s)", flush=True)
h_handle.remove(); pairs_f.close()
S, L = np.array(scores), np.array(labels)
def prf(th):
    pred = S >= th; tp, fp, fn = int((pred & (L == 1)).sum()), int((pred & (L == 0)).sum()), int((~pred & (L == 1)).sum())
    p_, r_ = tp / max(tp + fp, 1), tp / max(tp + fn, 1); return {"threshold": th, "precision": p_, "recall": r_, "f1": 2 * p_ * r_ / max(p_ + r_, 1e-9)}
tau_e = float(gm.cfg.abox_tau_e); at_tau = prf(tau_e); pred = S >= 0.5
tp, fp, fn = int((pred & (L == 1)).sum()), int((pred & (L == 0)).sum()), int((~pred & (L == 1)).sum())
prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
order = np.argsort(S); ranks = np.empty(len(S)); ranks[order] = np.arange(len(S)); n1, n0 = L.sum(), (L == 0).sum()
auc = float((ranks[L == 1].sum() - n1 * (n1 - 1) / 2) / max(n1 * n0, 1))
bins = np.minimum((S * 10).astype(int), 9); ece = float(sum(abs(S[bins == b].mean() - L[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any()))
metrics = {"n_images": len(ann), "abox_detection": {"precision": prec, "recall": rec, "f1": 2*prec*rec/max(prec+rec, 1e-9), "auc": auc, "ece10": ece, "threshold": 0.5, "n_category_decisions": int(len(S)), "at_deployed_tau_e": at_tau},
           "abox_entities": dict(ent), "abox_entity_rates": {"matched_frac_iou50": ent["matched_entities"] / max(ent["entities"], 1), "false_entity_frac_iou50": ent["false_entities"] / max(ent["entities"], 1),
           "missed_instance_frac_iou50": ent["missed_instances"] / max(ent["gold_instances"], 1), "split_frac_iou50": ent["split_instances"] / max(ent["gold_instances"], 1), "merge_frac_iou50": ent["merged_entities"] / max(ent["entities"], 1),
           "entity_centre_in_compatible_gold_frac": ent["entities_centre_in_gold"] / max(ent["entities"], 1), "coco_typed_entity_frac": ent["entities_coco_typed"] / max(ent["entities"], 1),
           "coco_typed_entity_centre_in_gold_frac": ent["entities_centre_in_gold"] / max(ent["entities_coco_typed"], 1),
           "gold_instance_covered_by_centre_frac": ent["gold_covered_by_centre"] / max(ent["gold_instances"], 1), "gold_instance_split_2plus_entities_frac": ent["gold_with_2plus_entities"] / max(ent["gold_instances"], 1),
           "note": "ABox entities are 4-connected cell clusters (>=2 cells), not detections; IoU>=0.5 against instance boxes is reported but the centre-in-box criterion is the meaningful one"},
           "hierarchy_lift_ancestor_detected": lift_ok / max(lift_n, 1), "lift_checks": lift_n,
           "router": {"mention_positions": rt_n["mention"], "top1_acc": rt["mention_top1"] / max(rt_n["mention"], 1), "top8_acc": rt["mention_top8"] / max(rt_n["mention"], 1),
                      "top1_acc_samepos": rt["mention_top1_samepos"] / max(rt_n["mention"], 1), "top8_acc_samepos": rt["mention_top8_samepos"] / max(rt_n["mention"], 1),
                      "top5_acc": rt["mention_top5"] / max(rt_n["mention"], 1), "first_token_positions": rt_n["first"], "first_top1_acc": rt["first_top1"] / max(rt_n["first"], 1), "first_top8_acc": rt["first_top8"] / max(rt_n["first"], 1),
                      "mention_mean_p": rt["mention_p"] / max(rt_n["mention"], 1), "nonmention_positions": rt_n["nonmention"], "nonmention_mean_p": rt["nonmention_p"] / max(rt_n["nonmention"], 1),
                      "nonmention_routed_frac": rt["nonmention_routed"] / max(rt_n["nonmention"], 1), "examples": examples},
           "categories_without_concept": json.load(open(C / "oracle_abox_coco_val2014.meta.json"))}
man = {"run_id": out.name, "exp": a.exp, "model": a.name, "model_source": a.ckpt, "benchmark": "grounding_audit", "n": len(ann), "seed": a.seed,
       "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0,
       "ground_env": {k: v for k, v in os.environ.items() if k.startswith("GROUND_")}, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "?")}
js = json.dumps({"manifest": man, "metrics": metrics}, indent=1)
(out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
print(json.dumps(metrics, indent=1)); print("→", out)
