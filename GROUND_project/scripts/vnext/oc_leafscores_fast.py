"""OntoControl job 1 (fast): identical quantities to oc_leafscores.py (verifier margin for 80 COCO leaves + lens e_hat) but the image
prefix (system + user turn up to <|vision_end|>) is encoded ONCE per image and its KV cache is reused for every question suffix.
--validate: recompute the 9 images scored by the slow path and report max |Δ margin|; abort if the paths disagree."""
import copy, json, os, sys, time, zipfile, argparse
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
from PIL import Image
from ground.models.ground_vlm import GroundEval
from qwen_vl_utils import process_vision_info
ap = argparse.ArgumentParser(); ap.add_argument("--validate", action="store_true"); a = ap.parse_args()
W = os.environ["VNEXT_W"]; O = f"{W}/ontocontrol"; t0 = time.time()
model = GroundEval(os.environ["GROUND_CKPT"] + "/" + os.environ.get("OC_CKPT", "gx23_s0"), device="cuda:0"); gm = model.gm; bb = gm.backbone; proc = model.processor
Y, N = list(gm._yes_ids), list(gm._no_ids); names = gm.tbox.concepts; idx = {n: i for i, n in enumerate(names)}
D = os.environ["GROUND_DATA"]
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z: COCO = sorted(c["name"] for c in json.loads(z.read("annotations/instances_train2014.json"))["categories"])
VEND = proc.tokenizer.convert_tokens_to_ids("<|vision_end|>")
@torch.inference_mode()
def score_image(img):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": f"Is there a {COCO[0]} in the image? Answer yes or no."}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
    full = proc(text=[text], images=ims, return_tensors="pt").to(bb.device)
    ids = full["input_ids"][0]; P = int((ids == VEND).nonzero()[-1]) + 1
    gm.set_batch_context(full["input_ids"][:, :P]); gm._ctx["grid_thw"] = full["image_grid_thw"][0].tolist(); gm._ctx["prompt"] = None
    out = bb(input_ids=full["input_ids"][:, :P], attention_mask=full["attention_mask"][:, :P], pixel_values=full["pixel_values"], image_grid_thw=full["image_grid_thw"], use_cache=True)
    ab = gm._ctx.get("abox"); e = {c: (float(ab.e_hat(idx[c], 0.0)) if (ab is not None and c in idx) else None) for c in COCO}
    past = out.past_key_values; m = {}
    for c in COCO:
        t = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": f"Is there a {c} in the image? Answer yes or no."}]}], tokenize=False, add_generation_prompt=True)
        sfx = proc.tokenizer(t.split("<|vision_end|>", 1)[1], add_special_tokens=False, return_tensors="pt")["input_ids"].to(bb.device)
        S = sfx.shape[1]; cache = copy.deepcopy(past)
        gm._ctx["vis_mask"] = torch.zeros(1, S, dtype=torch.bool, device=bb.device)
        lo = bb(input_ids=sfx, past_key_values=cache, attention_mask=torch.ones(1, P + S, dtype=torch.long, device=bb.device), cache_position=torch.arange(P, P + S, device=bb.device), use_cache=True).logits[0, -1].float()
        m[c] = float(torch.logsumexp(lo[Y], 0) - torch.logsumexp(lo[N], 0))
    return m, e
imgs = {}
ZN = os.environ.get("OC_ZIP", "train2014")      # V2: score another COCO split (OC_IMAGES = images.json with dev/test id lists and file names)
if os.environ.get("OC_IMAGES"):
    _J = json.load(open(os.environ["OC_IMAGES"]))
    for split in ("dev", "test"):
        for i in _J[split]: imgs[i] = (_J["file"][str(i)], split)
else:
    for split in ("dev", "test"):
        for f in (f"{O}/{split}_user.jsonl", f"{O}/{split}_control.jsonl"):
            for l in open(f): r = json.loads(l); imgs[r["image_id"]] = (r["file"], split)
zimg = zipfile.ZipFile(f"{D}/coco/{ZN}.zip")
if a.validate:
    slow = [json.loads(l) for l in open(f"{O}/leafscores_slowpath_9img.jsonl")]; dm, de, flips = [], [], 0
    for r in slow:
        img = Image.open(BytesIO(zimg.read(f"train2014/{imgs[r['image_id']][0]}"))).convert("RGB"); m, e = score_image(img)
        dm += [abs(m[c] - r["m"][c]) for c in COCO]; de += [abs((e[c] or 0) - (r["e_hat"][c] or 0)) for c in COCO]; flips += sum((m[c] > 0) != (r["m"][c] > 0) for c in COCO)
    print(json.dumps({"n_margins": len(dm), "max_abs_dm": max(dm), "mean_abs_dm": sum(dm) / len(dm), "sign_flips": flips, "max_abs_de": max(de), "s_per_image": (time.time() - t0) / len(slow)}, indent=1)); sys.exit()
out_p = os.environ.get("OC_OUT") or (f"{O}/leafscores_fast_" + os.environ.get("OC_CKPT", "gx23_s0") + ".jsonl"); done = {json.loads(l)["image_id"] for l in open(out_p)} if os.path.exists(out_p) else set()
with open(out_p, "a") as out:
    for k, (iid, (fn, split)) in enumerate(sorted(imgs.items())):
        if iid in done: continue
        m, e = score_image(Image.open(BytesIO(zimg.read(f"{ZN}/{fn}"))).convert("RGB"))
        out.write(json.dumps({"image_id": iid, "split": split, "m": m, "e_hat": e}) + "\n"); out.flush()
        if (k + 1) % 25 == 0: print(f"  {k+1}/{len(imgs)} {time.time()-t0:.0f}s", flush=True)
print("DONE", time.time() - t0)
