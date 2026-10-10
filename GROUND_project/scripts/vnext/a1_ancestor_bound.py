"""vNext Stage-A diagnostic A1 (DEV only): does ontology-consistent belief repair of the model's own verifier separate
hallucinated from gold caption objects better than the raw verifier margin?
Data: analysis mention set from DEV caption runs (Cursor experiments/caption_evidence/gx23c8_s{0,1,2}/mentions.jsonl; 593 captions,
1,506 mentions; DEV COCO-train images; never test). For each mention C: m(C) = logit P(yes) - logit P(no) for
"Is there a <C> in the image? Answer yes or no." (gx23_s0, LM margin, no fusion). Ancestors A(C) = T-Box parents and grandparents that
are physical concepts and not in an abstract stoplist; m(D) for each D in A(C). Repaired belief (Frechet bound, C ⊑ D => P(C) <= P(D)):
b(C) = min(m(C), min_{D in A(C)} m(D)). Control: same bound with A(C') of a RANDOM other COCO concept (shuffled ontology, seed 0).
Output: per-mention rows + AUC(halluc | -m), AUC(halluc | -b), AUC(halluc | -b_shuffled), and how often the bound binds."""
import json, os, random, sys, time
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
from io import BytesIO
import zipfile
from PIL import Image
from ground.models.ground_vlm import GroundEval
from ground.ontology.store import TBox
from ground.modules.evidence import physical_mask
W = os.environ["VNEXT_W"]; OUT = f"{W}/runs/A1_ancestor_bound"; os.makedirs(OUT, exist_ok=True)
SRC = "/home/tahirahmad/GROUND_Code-Cursor/experiments/caption_evidence"
ABSTRACT = {"entity", "physical entity", "object", "whole", "artifact", "instrumentality", "organism", "living thing", "matter", "substance", "thing", "unit", "causal agent",
            "abstraction", "group", "structure", "device", "commodity", "covering", "container", "nutriment", "food", "solid", "material", "part", "relation", "attribute",
            "self-propelled vehicle", "even-toed ungulate", "odd-toed ungulate", "placental", "mammal", "vertebrate", "chordate", "ungulate", "conveyance", "equipment", "implement"}
t0 = time.time()
model = GroundEval(os.environ["GROUND_CKPT"] + "/gx23_s0", device="cuda:0"); gm = model.gm; Y, N = gm._yes_ids, gm._no_ids
tb = TBox.load(os.environ["GROUND_CKPT"] + "/geometry_v23_s0/tbox_train_pruned.json"); names = tb.concepts; idx = {n: i for i, n in enumerate(names)}
phys = physical_mask(tb); par = {}
for a, b in map(tuple, tb.sub): par.setdefault(a, []).append(b)
def ancestors(name):
    c = idx.get(name)
    if c is None: return []
    out = []
    for p in par.get(c, []):
        out.append(p); out += par.get(p, [])
    return sorted({names[x] for x in out if bool(phys[x]) and names[x] not in ABSTRACT and len(names[x]) > 2})
class Grab:
    def __init__(s): s.m = None
    def __call__(s, ids, scores):
        if s.m is None:
            sc = scores[0].float(); s.m = float(torch.logsumexp(sc[Y], 0) - torch.logsumexp(sc[N], 0))
        return scores
def margin(img, obj, cache):
    if obj in cache: return cache[obj]
    g = Grab(); orig = gm.generate
    def gen(max_new_tokens=1, **inputs):
        gm.set_batch_context(inputs["input_ids"]); thw = inputs.get("image_grid_thw"); gm._ctx["grid_thw"] = thw[0].tolist() if thw is not None else None
        return gm.backbone.generate(**inputs, max_new_tokens=1, do_sample=False, use_cache=True, logits_processor=[g])
    gm.generate = gen
    try: model.generate(img, f"Is there a {obj} in the image? Answer yes or no.", max_new_tokens=1)
    finally: gm.generate = orig
    cache[obj] = g.m; return g.m
rows = [json.loads(l) for s in (0, 1, 2) for l in open(f"{SRC}/gx23c8_s{s}/mentions.jsonl")]
coco = sorted({r["object"] for r in rows}); rng = random.Random(0); perm = coco[:]; rng.shuffle(perm); SHUF = dict(zip(coco, perm))
data = os.environ["GROUND_DATA"]; files = {}
with zipfile.ZipFile(f"{data}/coco/annotations_trainval2014.zip") as z:
    for im in json.loads(z.read("annotations/instances_train2014.json"))["images"]: files[im["id"]] = im["file_name"]
zimg = zipfile.ZipFile(f"{data}/coco/train2014.zip")
by_img = {}
for r in rows: by_img.setdefault(r["image_id"], []).append(r)
out = open(f"{OUT}/mentions_with_ancestors.jsonl", "w"); n = 0
for k, (iid, ms) in enumerate(by_img.items()):
    img = Image.open(BytesIO(zimg.read(f"train2014/{files[iid]}"))).convert("RGB"); cache = {}
    for r in ms:
        o = r["object"]; A = ancestors(o); As = ancestors(SHUF[o])
        mC = margin(img, o, cache); mA = {a: margin(img, a, cache) for a in A}; mS = {a: margin(img, a, cache) for a in As}
        out.write(json.dumps({"image_id": iid, "object": o, "halluc": r["halluc"], "run": r.get("run"), "m": mC, "m_cursor": r.get("lm_margin"), "ancestors": mA, "shuffled_ancestors": mS, "shuffled_from": SHUF[o]}) + "\n"); n += 1
    if (k + 1) % 25 == 0: out.flush(); print(f"  {k+1}/{len(by_img)} images, {n} mentions, {time.time()-t0:.0f}s", flush=True)
out.close()
# ---- analysis
def auc(pos, neg):
    if not pos or not neg: return None
    s = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg); return s / (len(pos) * len(neg))
R = [json.loads(l) for l in open(f"{OUT}/mentions_with_ancestors.jsonl")]
def score(r, which):
    m = r["m"]
    if which == "raw": return -m
    A = r["ancestors"] if which == "repaired" else r["shuffled_ancestors"]
    return -min([m] + list(A.values()))
res = {"n_mentions": len(R), "n_halluc": sum(r["halluc"] for r in R), "with_ancestor": sum(1 for r in R if r["ancestors"]),
       "bound_binds_real": sum(1 for r in R if r["ancestors"] and min(r["ancestors"].values()) < r["m"]), "bound_binds_shuffled": sum(1 for r in R if r["shuffled_ancestors"] and min(r["shuffled_ancestors"].values()) < r["m"])}
for w in ("raw", "repaired", "shuffled"):
    res[f"auc_{w}"] = auc([score(r, w) for r in R if r["halluc"]], [score(r, w) for r in R if not r["halluc"]])
res["wall_s"] = time.time() - t0; res["DEV_ONLY"] = True
json.dump(res, open(f"{OUT}/metrics.json", "w"), indent=1); print(json.dumps(res, indent=1))
