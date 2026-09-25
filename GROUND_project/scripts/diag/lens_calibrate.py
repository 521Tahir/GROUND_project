"""E18 — zero-shot region router: calibrate the anchor lens on DEV and package
it as region_router.pt (ADR-005 §1; METHODOLOGY 4.0.2).

The untrained lens z_v[c] (Eq. 20) at layer L already separates present /
absent DEV concepts (pooled AUC 0.95 @ L27). Per-concept training on the 79
COCO categories distorts the shared z-scale, so the deployed router is the
lens with a GLOBAL 2-parameter calibration fitted on DEV presence queries:

    p(c | v) = σ( a · (z_v[c] − z0) ),      null(v) = 1 − max_c p(c | v)

a, z0 by logistic regression of image-level presence on s = top8-mean_v z_v[c];
τ_e = the p threshold maximising DEV presence F1 (max over cells). Nothing is
fitted per concept; nothing touches COCO-val.

usage: python scripts/diag/lens_calibrate.py --layer 27 --n-dev 600 --out $GROUND_CKPT/region_router_zeroshot
"""
import argparse, io, json, os, sys, time, zipfile
from pathlib import Path
import torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.wrapper import VLM
from ground.models.ground_vlm import image_token_id_of
from ground.modules.router import lexical_anchor
from ground.ontology.store import TBox
from ground.train.region_router import RegionHead, MERGE

ap = argparse.ArgumentParser(); ap.add_argument("--layer", type=int, default=27)
ap.add_argument("--n-dev", type=int, default=600); ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda:0"); ap.add_argument("--backbone", default="qwen2_5_vl_7b")
args = ap.parse_args(); t0 = time.time()
data = Path(os.environ["GROUND_DATA"])
tb = TBox.load(os.environ.get("GROUND_TBOX", os.environ["GROUND_CKPT"] + "/geometry_s0/tbox_train_pruned.json")); names = tb.concepts
vlm = VLM(args.backbone, device=args.device); model, proc, tok = vlm.model, vlm.processor, vlm.tok
IS_QWEN = args.backbone.startswith("qwen")
dev = args.device; anchor = lexical_anchor(model.get_output_embeddings().weight, tok, names).to(dev)
img_tok = image_token_id_of(model)
def find(paths):
    for path in paths:
        obj = model
        try:
            for part in path.split("."): obj = getattr(obj, part)
            return obj
        except AttributeError: continue
    raise RuntimeError(paths)
dec = list(find(("model.language_model.layers", "model.layers"))); norm = find(("model.language_model.norm", "model.norm"))
cap = {}; h = dec[args.layer].register_forward_hook(lambda m, i, o: cap.__setitem__("hs", o[0] if isinstance(o, tuple) else o))
zf = zipfile.ZipFile(data / "coco" / "train2014.zip")
qs = [json.loads(l) for l in open(data / os.environ.get("GROUND_GROUNDING_DIR", "grounding") / "dev_presence.jsonl")]
by = {}
for q in qs: by.setdefault(q["image_id"], []).append(q)
imgs = sorted(by)[: args.n_dev]
from PIL import Image
from qwen_vl_utils import process_vision_info
rows = []   # (top8 z, max z, gold)
with torch.no_grad():
    for k, iid in enumerate(imgs):
        q0 = by[iid][0]   # 2026-09-25: grounding_med rows carry an image "path"
        img = (Image.open(q0["path"]) if "path" in q0 else
               Image.open(io.BytesIO(zf.read(f"train2014/{q0['file']}")))).convert("RGB")
        if IS_QWEN:
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Describe the image."}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ims, _ = process_vision_info(msgs)
            inp = proc(text=[text], images=ims, padding=True, return_tensors="pt").to(dev)
        else:   # llava-family: processor takes the image directly
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe the image."}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(images=img, text=text, return_tensors="pt").to(dev)
        model(**inp); vm = inp["input_ids"][0] == img_tok
        hv = norm(cap["hs"][0][vm]).float(); lg = hv @ anchor.T
        z = (lg - lg.mean(-1, keepdim=True)) / (lg.std(-1, keepdim=True) + 1e-6)
        for q in by[iid]:
            col = z[:, q["cid"]]
            rows.append((float(col.topk(min(8, col.numel())).values.mean()), float(col.max()), q["gold"]))
        if k % 100 == 0: print(f"  {k}/{len(imgs)} {time.time()-t0:.0f}s", flush=True)
h.remove()
s8 = torch.tensor([r[0] for r in rows]); smax = torch.tensor([r[1] for r in rows]); y = torch.tensor([float(r[2]) for r in rows])
def auc(sc):
    pos = sc[y == 1]; neg = sc[y == 0]
    return float(((pos[:, None] > neg[None, :]).float() + 0.5 * (pos[:, None] == neg[None, :]).float()).mean())
# logistic calibration on the top8 score: p = σ(a (s − z0))
a = torch.tensor(1.0, requires_grad=True); z0 = torch.tensor(float(s8.mean()), requires_grad=True)
opt = torch.optim.Adam([a, z0], lr=0.05)
for _ in range(2000):
    loss = torch.nn.functional.binary_cross_entropy_with_logits(a * (s8 - z0), y)
    opt.zero_grad(); loss.backward(); opt.step()
a_, z0_ = float(a), float(z0)
# tau_e on the MAX-cell probability (what build_abox thresholds)
pmax = torch.sigmoid(a_ * (smax - z0_))
best = (0, 0.5)
for t in torch.linspace(0.05, 0.95, 91):
    pred = pmax >= t; tp = float((pred & (y == 1)).sum()); fp = float((pred & (y == 0)).sum()); fn = float((~pred & (y == 1)).sum())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    if f1 > best[0]: best = (f1, float(t))
res = {"zero_shot": True, "backbone": args.backbone, "layer": args.layer, "n_dev_images": len(imgs), "n_queries": len(rows),
       "auc_top8": auc(s8), "auc_max": auc(smax), "a": a_, "z0": z0_, "tau_e": best[1], "dev_presence_f1_at_tau": best[0],
       "calib_nll": float(loss)}
print(json.dumps(res, indent=1), flush=True)
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
N, H = anchor.shape
head = RegionHead(H, N, rank=1)
with torch.no_grad():
    head.B.zero_(); head.bias.fill_(-a_ * z0_); head.scale.fill_(a_); head.w_null.zero_(); head.b_null.fill_(-10.0)
torch.save({"heads": {f"{args.layer}.{k}": v for k, v in head.state_dict().items()}, "layers": [args.layer], "rank": 1,
            "best_layer": args.layer, "dev": {args.layer: {"top8": res["auc_top8"], "max": res["auc_max"]}},
            "calibration": res, "geometry": os.environ.get("GROUND_TBOX", os.environ["GROUND_CKPT"] + "/geometry_s0")}, out / "region_router.pt")
json.dump({"best_layer": args.layer, "dev": {str(args.layer): {"top8": res["auc_top8"], "max": res["auc_max"]}},
           "calibration": res}, open(out / "dev_metrics.json", "w"), indent=1)
print(f"[done] wrote {out}/region_router.pt {time.time()-t0:.0f}s", flush=True)
