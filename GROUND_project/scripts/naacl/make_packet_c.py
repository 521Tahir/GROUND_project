"""Packet C — blinded assertion-extraction / checker audit sample: 300 extracted assertions (is-a and same-entity compounds)
from the DEPLOYED captions (E54 ground_gx23c8, seed 0, strict extractor on the deployed T-Box split), each with the text
window, the two concept names, the checker's verdict (violation / no violation) and the closed-disjointness fact used.
Annotators judge: (1) is the assertion really asserted positively of one entity; (2) are the two names the right concepts;
(3) is a flagged contradiction real, a different-entity coexistence, or a checker error. No model identity is shown."""
import json, os, random, re, sys
from pathlib import Path
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.ontology.store import TBox
from ground.eval.extractor import ConsistencyChecker, _norm_words
R = Path(os.environ["GROUND_RESULTS"]); RUN_ROOT = Path(os.environ["RUN_ROOT"]); C = Path(os.environ["GROUND_CKPT"])
tb = TBox.load(C / "geometry_v23_s0" / "tbox_train_pruned.json"); chk = ConsistencyChecker(tb, strict=True); names = tb.concepts
rng = random.Random(0); items = []
for p in sorted(R.glob("E54/E54_ground_gx23c8_captions_n500_s0/predictions.jsonl")):
    for r in map(json.loads, open(p)):
        cap = r.get("caption", "") or ""; a = chk.extract_assertions(cap)
        for x, y in a["isa"]:
            items.append({"image_id": r.get("image_id"), "type": "is-a", "subject": names[x], "object": names[y], "flagged_violation": bool(x != y and chk._isa_violates(x, y)), "text": cap[:600]})
        for x, y in a["same"]:
            items.append({"image_id": r.get("image_id"), "type": "same-entity compound", "subject": names[x], "object": names[y], "flagged_violation": (x, y) in chk.disj or (y, x) in chk.disj, "text": cap[:600]})
viol = [i for i in items if i["flagged_violation"]]; non = [i for i in items if not i["flagged_violation"]]
rng.shuffle(viol); rng.shuffle(non); sample = viol[:min(150, len(viol))] + non[:300 - min(150, len(viol))]; rng.shuffle(sample)
for k, it in enumerate(sample): it["item_id"] = f"C{k:03d}"
out = RUN_ROOT / "annotations" / "packets"; out.mkdir(parents=True, exist_ok=True)
json.dump({"instructions": __doc__, "population": {"assertions": len(items), "flagged": len(viol)}, "items": sample}, open(out / "assertion_checker_pack_300.json", "w"), indent=1, ensure_ascii=False)
print(f"population {len(items)} assertions ({len(viol)} flagged); packet {len(sample)} items -> {out/'assertion_checker_pack_300.json'}")
