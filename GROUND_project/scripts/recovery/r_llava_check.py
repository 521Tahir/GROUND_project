"""E9v2 interface check (§7): LLaVA-1.5 + GROUND (llava_gx23_s0, router L28) with the V2 span penalties — verify tokenizer-based
first-token index, image-token grid / ABox construction, hooks and the v2 processor on 6 DEV images before any full run."""
import json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.recovery.common import *
from ground.eval.captions import PROMPT
t0 = time.time(); model = load_ground("llava_gx23_s0"); gm = model.gm; imgs = DevImages(); ids = splits()["pilot_captions_120"][:6]
info = {"backbone": getattr(model, "backbone_name", None), "hidden": int(gm.backbone.config.text_config.hidden_size) if hasattr(gm.backbone.config, "text_config") else None, "agca_layers": list(gm.cfg.agca_layers), "region_layer": getattr(gm, "_region_layer", None),
        "evidence_index_tokens": len(gm._evidence_index) if gm._evidence_index else 0, "scrd_v2_spec": os.environ.get("GROUND_SCRD_V2"), "image_token_id": int(gm.image_token_id)}
rows = []
for i in ids:
    gm._ctx.pop("scrd_trace", None); torch.manual_seed(0); cap = model.generate(imgs(i), PROMPT, max_new_tokens=96)
    ab = gm._ctx.get("abox"); st = gm._ctx.get("scrd_v2_stats")
    rows.append({"image_id": i, "caption": cap[:300], "n_entities": len(ab.entities) if ab is not None else None, "vis_tokens": int(gm._ctx["vis_mask"].sum()) if gm._ctx.get("vis_mask") is not None else None, "grid_thw": gm._ctx.get("grid_thw"), "v2_stats": st, "n_trace": len(gm._ctx.get("scrd_trace", []))})
    print(rows[-1], flush=True)
m = {**info, "n_images": len(ids), "abox_built_on": sum(1 for r in rows if r["n_entities"]), "v2_processor_active": any(r["v2_stats"] for r in rows), "wall_s": time.time() - t0, "DEV_ONLY": True}
print(json.dumps(m, indent=1)); write_result("E9v2_interface_check", "llava_gx23_s0_AB1", m, rows=rows)
