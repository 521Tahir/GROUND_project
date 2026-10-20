"""GROUND V5 detector evidence on the V3, V2 (fresh val2014) and historical (train2014) benchmark images: OWLv2-large with per-class box
scores after NMS (owl_coco), OWLv2 maximum over a 2x2 tiling for small objects (owl_tiles) and Grounding-DINO-base (gdino_coco), for the
80 COCO leaves. Ontology-independent, identical prompts for every image, deterministic. The Qwen2.5-VL-7B leaf margins already exist for
these images (ontocontrol/{v3,v2}/leaves_qwen7b.jsonl, ontocontrol/gen_qwen2_5_vl_7b_leaves.jsonl) and are not recomputed.
Detector code is the V4 evidence runner's (oc_v4_evidence.py, det mode), executed unchanged. OC_V5_SET in {v3, v2, hist}; resumable.
Output: ontocontrol/v5/evidence/<set>_<name>.jsonl"""
import json, os, sys, time, zipfile, collections
from io import BytesIO
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import v4_jsonl
W = os.environ["VNEXT_W"]; O = f"{W}/ontocontrol"; EVD = f"{O}/v5/evidence"; os.makedirs(EVD, exist_ok=True); D = os.environ["GROUND_DATA"]; SET = os.environ["OC_V5_SET"]
MODE = os.environ.get("OC_V5_MODE", "det")   # det (OWLv2 boxes/tiles + Grounding-DINO) or mllm (Qwen2.5-VL-7B leaf margins, V5 images only)
if SET in ("v3", "v2", "v5"):
    J = json.load(open(f"{O}/{SET}/images.json")); IMGS = J["dev"] + J["test"]; FILE = {int(k): v for k, v in J["file"].items()}; ZIPN = "val2014"
else:
    R = [json.loads(l) for sp in ("dev", "test") for l in open(f"{O}/{sp}_user.jsonl")]; FILE = {r["image_id"]: r["file"] for r in R}; IMGS = sorted(FILE); ZIPN = "train2014"
if os.environ.get("OC_SMOKE"): IMGS = IMGS[:2]
import torch
from PIL import Image
from transformers import Owlv2Processor, Owlv2ForObjectDetection, AutoProcessor, AutoModelForZeroShotObjectDetection
from torchvision.ops import nms
COCO = sorted(c["name"] for c in json.loads(zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip").read("annotations/instances_val2014.json"))["categories"])
Z = zipfile.ZipFile(f"{D}/coco/{ZIPN}.zip")
def load_img(i): return Image.open(BytesIO(Z.read(f"{ZIPN}/{FILE[i]}"))).convert("RGB")
def a_(w): return ("an " if w[0] in "aeiou" else "a ") + w
def done_ids(name):
    p = f"{EVD}/{SET}_{name}{'_smoke' if os.environ.get('OC_SMOKE') else ''}.jsonl"
    return p, ({json.loads(l)["image_id"] for l in open(v4_jsonl.repair(p))} if os.path.exists(p) else set())
if MODE == "mllm":   # identical arithmetic to oc_v4_evidence.py (mllm mode) and oc_v2_leaves.py: one cached image prefix, one suffix forward per leaf
    import copy
    from qwen_vl_utils import process_vision_info
    sys.path.insert(0, os.environ["GROUND_ROOT"]); from ground.models.wrapper import VLM
    vv = VLM("qwen2_5_vl_7b", device="cuda:0"); proc, M = vv.processor, vv.model; tok = proc.tokenizer
    YS = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("Yes", "yes", " Yes", " yes", "YES")}); NS = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("No", "no", " No", " no", "NO")})
    VEND = tok.convert_tokens_to_ids("<|vision_end|>")
    @torch.inference_mode()
    def prefill(img):
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "x"}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
        full = proc(text=[text], images=ims, return_tensors="pt").to(M.device); P = int((full["input_ids"][0] == VEND).nonzero()[-1]) + 1
        kw = {k: v for k, v in full.items() if k not in ("input_ids", "attention_mask")}
        out = M(input_ids=full["input_ids"][:, :P], attention_mask=full["attention_mask"][:, :P], use_cache=True, **kw)
        return (out.past_key_values, P, img)
    @torch.inference_mode()
    def ask(st, prompt):
        past, P, img = st
        t_ = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}], tokenize=False, add_generation_prompt=True)
        sfx = tok(t_.split("<|vision_end|>", 1)[1], add_special_tokens=False, return_tensors="pt")["input_ids"].to(M.device); S = sfx.shape[1]
        lg = M(input_ids=sfx, past_key_values=copy.deepcopy(past), attention_mask=torch.ones(1, P + S, dtype=torch.long, device=sfx.device),
               cache_position=torch.arange(P, P + S, device=sfx.device), use_cache=True).logits[0, -1].float()
        return float(torch.logsumexp(lg[YS], 0) - torch.logsumexp(lg[NS], 0))
    LQ = lambda c: f"Is there {a_(c)} in the image? Answer yes or no."
    p, done = done_ids("m7_coco"); fh = open(p, "a"); t0 = time.time()
    for k, i in enumerate(IMGS):
        if i in done: continue
        st = prefill(load_img(i)); fh.write(json.dumps({"image_id": i, "split": "dev" if i in J["dev"] else "test", "m": {c: ask(st, LQ(c)) for c in COCO}}) + "\n"); fh.flush()
        if (k + 1) % 25 == 0: print(f"{SET} mllm {k + 1}/{len(IMGS)} {time.time() - t0:.0f}s", flush=True)
    print("DONE", SET, "mllm", len(IMGS), time.time() - t0); sys.exit(0)
# ---- detector functions: identical to oc_v4_evidence.py (det mode) ----
src = open(f"{HERE}/oc_v4_evidence.py").read(); det = src[src.index("    oproc = Owlv2Processor"):src.index("    names_lvis = ")]
exec("\n".join(l[4:] for l in det.splitlines()))
jobs = ["owl_coco", "owl_tiles", "gdino_coco"]; outs = {n: done_ids(n) for n in jobs}; fhs = {n: open(outs[n][0], "a") for n in jobs}; t0 = time.time()
for k, i in enumerate(IMGS):
    todo = [n for n in jobs if i not in outs[n][1]]
    if not todo: continue
    img = load_img(i)
    if "owl_coco" in todo: s_, b_ = owl(img, COCO, boxes=True); fhs["owl_coco"].write(json.dumps({"image_id": i, "s": s_, "b": b_}) + "\n")
    if "owl_tiles" in todo:
        Wd, Ht = img.size; best = collections.defaultdict(float)
        for x0, y0 in ((0, 0), (Wd // 2, 0), (0, Ht // 2), (Wd // 2, Ht // 2)):
            s_, _ = owl(img.crop((x0, y0, x0 + Wd // 2, y0 + Ht // 2)), COCO)
            for c, v in s_.items(): best[c] = max(best[c], v)
        fhs["owl_tiles"].write(json.dumps({"image_id": i, "s": dict(best)}) + "\n")
    if "gdino_coco" in todo: s_, b_ = gdino(img, COCO); fhs["gdino_coco"].write(json.dumps({"image_id": i, "s": s_, "b": b_}) + "\n")
    for n in todo: fhs[n].flush()
    if (k + 1) % 25 == 0: print(f"{SET} {k + 1}/{len(IMGS)} {time.time() - t0:.0f}s", flush=True)
print("DONE", SET, len(IMGS), time.time() - t0)
