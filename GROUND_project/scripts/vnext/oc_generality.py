"""OntoControl generality (pre-registered 2026-10-10): does compile-then-verify transfer to other backbones WITHOUT any GROUND training?
For backbone X (llava_1_5_7b | internvl2_5_8b; plain public checkpoint, no GROUND modules):
  leaf margins   m_X(c) for all 80 COCO leaves on every OntoControl DEV+TEST image (o1 and o2 share images per split)
  B0             margin of 'Is there a "<Q>" in the image?' (same prompts as oc_baselines.py)
  B1-compiled    reasoner member list in context + question (same text as oc_baselines.py)
Margin = logsumexp(first-token logits over yes-variants) - logsumexp(no-variants), read by a logits processor on a 1-token greedy step
(no other processors are active for greedy 1-token decoding). Resumable (append-only jsonl).
Outputs: ontocontrol/gen_{X}_leaves.jsonl, ontocontrol/gen_{X}_questions{,_o2}.jsonl"""
import json, os, sys, time, zipfile, argparse
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
from PIL import Image
from transformers import LogitsProcessor, LogitsProcessorList
from ground.models.wrapper import VLM
ap = argparse.ArgumentParser(); ap.add_argument("--backbone", required=True); args = ap.parse_args()
W = os.environ["VNEXT_W"]; O = f"{W}/ontocontrol"; X = args.backbone; t0 = time.time()
model = VLM(X, device="cuda:0"); tok = model.tok
def ids(words):
    s = set()
    for w in words:
        t = tok(w, add_special_tokens=False)["input_ids"]
        t = [i for i in t if tok.decode([i]).strip()]          # drop SentencePiece leading-space-only pieces
        if t: s.add(t[0])
    return sorted(s)
Y = ids(("Yes", "yes", " Yes", " yes", "YES")); N = ids(("No", "no", " No", " no", "NO"))
print("yes ids", Y, [tok.decode([i]) for i in Y], "no ids", N, [tok.decode([i]) for i in N], flush=True)
class Cap(LogitsProcessor):
    def __init__(self): self.v = None
    def __call__(self, input_ids, scores):
        if self.v is None: lg = scores[0].float(); self.v = float(torch.logsumexp(lg[Y], 0) - torch.logsumexp(lg[N], 0))
        return scores
_tiles = {"key": None}
@torch.inference_mode()
def margin(img, prompt, key):
    c = Cap()
    if X == "internvl2_5_8b":
        from ground.models.internvl_util import load_image_tiles
        if _tiles["key"] != key: _tiles.update(key=key, pv=load_image_tiles(img, max_num=int(os.environ.get("OC_INTERNVL_MAXNUM", "1"))).to(torch.bfloat16).to(model.device))   # 2026-10-10: one 448px tile for ALL InternVL methods (cost; disclosed)
        model.model.chat(tok, _tiles["pv"], "<image>\n" + prompt, dict(max_new_tokens=1, do_sample=False, logits_processor=LogitsProcessorList([c])))
    else:
        model.generate(img, prompt, max_new_tokens=1, logits_processor=LogitsProcessorList([c]))
    return c.v
def a(w): return ("an " if w[0] in "aeiou" else "a ") + w
D = os.environ["GROUND_DATA"]; zimg = zipfile.ZipFile(f"{D}/coco/train2014.zip")
def load_img(f): return Image.open(BytesIO(zimg.read(f"train2014/{f}"))).convert("RGB")
LEAVES = sorted(json.loads(open(f"{O}/leafscores_fast_gx23_s0.jsonl").readline())["m"])
# 1) leaf margins on every image
imgs = {}
for sfx in ("", "_o2"):
    for split in ("dev", "test"):
        for l in open(f"{O}/{split}_user{sfx}.jsonl"):
            q = json.loads(l); imgs[q["image_id"]] = (q["file"], split)
lp = f"{O}/gen_{X}_leaves.jsonl"; done = {json.loads(l)["image_id"] for l in open(lp)} if os.path.exists(lp) else set()
with open(lp, "a") as f:
    for k, (iid, (fn, split)) in enumerate(sorted(imgs.items())):
        if iid in done: continue
        img = load_img(fn); m = {c: margin(img, f"Is there {a(c)} in the image? Answer yes or no.", iid) for c in LEAVES}
        f.write(json.dumps({"image_id": iid, "split": split, "m": m}) + "\n"); f.flush()
        if (k + 1) % 20 == 0: print(f"leaves {k+1}/{len(imgs)} {time.time()-t0:.0f}s", flush=True)
# 2) question-level baselines
if os.environ.get("OC_GEN_LEAVES_ONLY"): print("DONE leaves only", time.time() - t0); sys.exit()
for sfx in os.environ.get("OC_GEN_SUFFIXES", ",_o2").split(","):
    U = json.load(open(f"{O}/user_ontology{sfx}.json")); qp = f"{O}/gen_{X}_questions{sfx}.jsonl"
    done = {(json.loads(l)["split"], json.loads(l)["image_id"], json.loads(l)["category"]) for l in open(qp)} if os.path.exists(qp) else set()
    with open(qp, "a") as f:
        for split in ("dev", "test"):
            qs = [json.loads(l) for l in open(f"{O}/{split}_user{sfx}.jsonl")]
            for k, q in enumerate(qs):
                if (split, q["image_id"], q["category"]) in done: continue
                img = load_img(q["file"]); Q = q["category"]
                ask = f"Is there {a(Q)} in the image? Answer yes or no." if U[Q]["family"] in ("F4", "WN", "WNedit") else f'Is there a "{Q}" in the image? Answer yes or no.'
                comp = f'In this task, "{Q}" means any of the following and nothing else: {", ".join(U[Q]["members"])}.'
                f.write(json.dumps({**q, "split": split, "m_B0": margin(img, ask, q["image_id"]), "m_B1_compiled": margin(img, comp + " " + ask, q["image_id"])}) + "\n")
                if (k + 1) % 200 == 0: f.flush(); print(f"q{sfx} {split} {k+1}/{len(qs)} {time.time()-t0:.0f}s", flush=True)
print("DONE", time.time() - t0)
