"""P3 analysis (§5): suppression-error classification from the deployed S-CRD trace vs the no-S-CRD and backbone captions
on the same DEV images. Gold objects are used OFFLINE only. Writes diagnosis/suppression_summary.json + sampled traces."""
import json, os, sys, collections, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.recovery.common import OUT
from ground.eval.chair import COCO_SYNONYMS, extract_coco_objects
name2coco = {}
for obj, syns in COCO_SYNONYMS.items():
    for w in [obj] + list(syns): name2coco.setdefault(w, obj)
def load(v): return {r["image_id"]: r for r in map(json.loads, open(OUT / "results" / "P3_scrd_trace" / v / "trace.jsonl"))}
dep, nos, bb = load("deployed_configB_s0"), load("noscrd_s0"), load("backbone_qwen")
ids = sorted(set(dep) & set(nos) & set(bb)); S = collections.Counter(); per_img = []
for i in ids:
    g = set(dep[i]["gold_objects"]); od, on, ob = set(dep[i]["objects"]), set(nos[i]["objects"]), set(bb[i]["objects"])
    S["supported_suppressed(vs_noscrd)"] += len((on & g) - od); S["unsupported_removed(vs_noscrd)"] += len((on - g) - od)
    S["supported_added(vs_noscrd)"] += len((od & g) - on); S["unsupported_added(vs_noscrd)"] += len((od - g) - on)
    S["retained_correct"] += len(od & on & g); S["supported_suppressed(vs_backbone)"] += len((ob & g) - od); S["unsupported_removed(vs_backbone)"] += len((ob - g) - od)
    S["words_dep"] += len(dep[i]["caption"].split()); S["words_nos"] += len(nos[i]["caption"].split()); S["words_bb"] += len(bb[i]["caption"].split())
    ev = dep[i]["events"]; S["events"] += len(ev)
    ents = dep[i].get("entities", []); S["entities"] += len(ents); S["entities_nonphysical_like"] += sum(1 for e in ents if e["concept"] in ("a", "image", "view", "color", "set", "lot", "b") or len(e["concept"]) <= 2)
    # per-event classification
    last = {}
    for e in ev:
        c = e["concept_name"]; coco = name2coco.get(c); k = e.get("entity_id"); step = e.get("step")
        S["ev_total"] += 1
        if k is None: S["ev_scene_level_evidence(no_entity)"] += 1
        if e.get("visual_penalty", 0) > 0 and e.get("raw_conflict", 0) == 0: S["ev_absence_only(missing_evidence_as_falsity)"] += 1
        if e.get("raw_conflict", 0) > 0: S["ev_conflict"] += 1
        if e.get("conflict_source") == "assertion": S["ev_conflict_from_prior_assertion"] += 1
        tok = (e.get("token_str") or "").strip().lower()
        if tok and c and not c.lower().startswith(tok): S["ev_token_not_prefix_of_concept"] += 1
        if tok and c and len(tok) < len(c.replace(" ", "")) : S["ev_shared_or_partial_prefix"] += 1
        if coco is not None:
            S["ev_coco_checkable"] += 1
            if coco in g: S["ev_penalised_SUPPORTED_object"] += 1
            else: S["ev_penalised_unsupported_object"] += 1
        key = (k, c)
        if key in last and step is not None and last[key] is not None and step - last[key] <= 2: S["ev_repeated_same_concept_within_2_steps"] += 1
        last[key] = step
        if e.get("p_before", 0) > 0.3: S["ev_high_prob_candidate(p>0.3)"] += 1
        if e.get("p_before", 0) > 0.3 and coco is not None and coco in g: S["ev_high_prob_SUPPORTED_suppressed"] += 1
    per_img.append({"image_id": i, "gold": sorted(g), "dep": sorted(od), "noscrd": sorted(on), "backbone": sorted(ob), "n_events": len(ev), "n_entities": len(ents),
                    "supported_lost": sorted((on & g) - od), "unsupported_removed": sorted((on - g) - od)})
n = len(ids)
summary = {"n_images": n, "counts": dict(S), "rates": {"events_per_caption": S["events"] / n, "supported_suppressed_per_caption(vs_noscrd)": S["supported_suppressed(vs_noscrd)"] / n, "unsupported_removed_per_caption(vs_noscrd)": S["unsupported_removed(vs_noscrd)"] / n,
    "ratio_supported_lost_to_unsupported_removed": S["supported_suppressed(vs_noscrd)"] / max(S["unsupported_removed(vs_noscrd)"], 1), "frac_events_scene_level": S["ev_scene_level_evidence(no_entity)"] / max(S["ev_total"], 1),
    "frac_events_absence_only": S["ev_absence_only(missing_evidence_as_falsity)"] / max(S["ev_total"], 1), "frac_checkable_events_on_SUPPORTED_objects": S["ev_penalised_SUPPORTED_object"] / max(S["ev_coco_checkable"], 1),
    "frac_events_shared_or_partial_prefix": S["ev_shared_or_partial_prefix"] / max(S["ev_total"], 1), "frac_entities_nonphysical_like": S["entities_nonphysical_like"] / max(S["entities"], 1)},
    "leading_failure_modes": None}
r = summary["rates"]; modes = sorted([("absence_only_penalties(missing evidence as falsity)", r["frac_events_absence_only"]), ("scene_level_evidence_applied_without_entity", r["frac_events_scene_level"]), ("shared/partial_prefix_penalised", r["frac_events_shared_or_partial_prefix"]), ("penalties_on_supported_objects", r["frac_checkable_events_on_SUPPORTED_objects"])], key=lambda x: -x[1])
summary["leading_failure_modes"] = modes
os.makedirs(OUT / "diagnosis", exist_ok=True); json.dump(summary, open(OUT / "diagnosis" / "suppression_summary.json", "w"), indent=1)
with open(OUT / "diagnosis" / "per_image_objects.jsonl", "w") as f:
    for p in per_img: f.write(json.dumps(p) + "\n")
# sampled traces: 15 images with supported losses, with their highest-probability suppressed supported events
samp = [p for p in per_img if p["supported_lost"]][:15]
with open(OUT / "diagnosis" / "sampled_traces.jsonl", "w") as f:
    for p in samp:
        ev = sorted([e for e in dep[p["image_id"]]["events"] if name2coco.get(e["concept_name"]) in p["supported_lost"]], key=lambda e: -e.get("p_before", 0))[:8]
        f.write(json.dumps({"image_id": p["image_id"], "supported_lost": p["supported_lost"], "deployed_caption": dep[p["image_id"]]["caption"][:600], "noscrd_caption": nos[p["image_id"]]["caption"][:600], "top_events": ev}) + "\n")
print(json.dumps(summary, indent=1))
