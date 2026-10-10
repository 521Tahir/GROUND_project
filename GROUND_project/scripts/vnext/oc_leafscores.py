"""OntoControl job 1 (GROUND evidence): per image, for every COCO leaf concept C: verifier margin m(C) (gx23_s0, 'Is there a <C> in the image?
Answer yes or no.', LM margin, as in A1/B1) and lens evidence e_hat(C) from the image ABox built at prefill. Cached once; reused by all GROUND-ONTO
variants and the shuffled-ontology control (no per-question compute)."""
import json, os, sys, time, zipfile
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
from PIL import Image
from ground.models.ground_vlm import GroundEval
W = os.environ["VNEXT_W"]; O = f"{W}/ontocontrol"; t0 = time.time()
model = GroundEval(os.environ["GROUND_CKPT"] + "/gx23_s0", device="cuda:0"); gm = model.gm; Y, N = gm._yes_ids, gm._no_ids
names = gm.tbox.concepts; idx = {n: i for i, n in enumerate(names)}
D = os.environ["GROUND_DATA"]
with zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip") as z: COCO = sorted(c["name"] for c in json.loads(z.read("annotations/instances_train2014.json"))["categories"])
imgs = {}
for split in ("dev", "test"):
    for f in (f"{O}/{split}_user.jsonl", f"{O}/{split}_control.jsonl"):
        for l in open(f): r = json.loads(l); imgs[r["image_id"]] = (r["file"], split)
class Grab:
    def __init__(s): s.m = None
    def __call__(s, ids, scores):
        if s.m is None: sc = scores[0].float(); s.m = float(torch.logsumexp(sc[Y], 0) - torch.logsumexp(sc[N], 0))
        return scores
def margin(img, obj):
    g = Grab(); orig = gm.generate
    def gen(max_new_tokens=1, **inputs):
        gm.set_batch_context(inputs["input_ids"]); thw = inputs.get("image_grid_thw"); gm._ctx["grid_thw"] = thw[0].tolist() if thw is not None else None
        return gm.backbone.generate(**inputs, max_new_tokens=1, do_sample=False, use_cache=True, logits_processor=[g])
    gm.generate = gen
    try: model.generate(img, f"Is there a {obj} in the image? Answer yes or no.", max_new_tokens=1)
    finally: gm.generate = orig
    return g.m
zimg = zipfile.ZipFile(f"{D}/coco/train2014.zip"); out_p = f"{O}/leafscores_gx23_s0.jsonl"
done = {json.loads(l)["image_id"] for l in open(out_p)} if os.path.exists(out_p) else set()
with open(out_p, "a") as out:
    for k, (iid, (fn, split)) in enumerate(sorted(imgs.items())):
        if iid in done: continue
        img = Image.open(BytesIO(zimg.read(f"train2014/{fn}"))).convert("RGB")
        m = {c: margin(img, c) for c in COCO}
        ab = gm._ctx.get("abox"); e = {c: (float(ab.e_hat(idx[c], 0.0)) if (ab is not None and c in idx) else None) for c in COCO}
        out.write(json.dumps({"image_id": iid, "split": split, "m": m, "e_hat": e}) + "\n"); out.flush()
        if (k + 1) % 10 == 0: print(f"  {k+1}/{len(imgs)} {time.time()-t0:.0f}s", flush=True)
print("DONE", time.time() - t0)
