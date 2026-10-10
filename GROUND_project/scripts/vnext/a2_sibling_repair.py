"""vNext Stage-A diagnostic A2 (DEV only): how many caption hallucinations are MISIDENTIFICATIONS that a T-Box-defined repair set could correct?
For every hallucinated mention C in the A1 analysis set (and an equal-size random sample of gold mentions as a control), query the model's
verifier on C's T-Box siblings S(C) = {D : D shares a parent with C, D is a COCO-mappable physical concept, D != C}. Report: fraction of hallucinated
mentions for which (i) some sibling verifies (m(D) > 0) and (ii) the best-verified sibling is a GOLD object of the image (a correct repair);
the same for gold mentions (repair would then be harmful); and the same with siblings drawn from a SHUFFLED ontology (control)."""
import json, os, random, sys, time, zipfile
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
from PIL import Image
from ground.models.ground_vlm import GroundEval
from ground.ontology.store import TBox
from ground.eval.chair import COCO_SYNONYMS
W = os.environ["VNEXT_W"]; OUT = f"{W}/runs/A2_sibling_repair"; os.makedirs(OUT, exist_ok=True); t0 = time.time()
model = GroundEval(os.environ["GROUND_CKPT"] + "/gx23_s0", device="cuda:0"); gm = model.gm; Y, N = gm._yes_ids, gm._no_ids
tb = TBox.load(os.environ["GROUND_CKPT"] + "/geometry_v23_s0/tbox_train_pruned.json"); names = tb.concepts; idx = {n: i for i, n in enumerate(names)}
par, chi = {}, {}
for a, b in map(tuple, tb.sub): par.setdefault(a, []).append(b); chi.setdefault(b, []).append(a)
syn2coco = {w: o for o, ws in COCO_SYNONYMS.items() for w in [o] + list(ws)}
coco_concepts = sorted(o for o in COCO_SYNONYMS if o in idx)
def siblings(o):
    c = idx.get(o)
    if c is None: return []
    s = {names[x] for p in par.get(c, []) for x in chi.get(p, []) if x != c}
    return sorted(x for x in s if x in syn2coco and syn2coco[x] != o)      # COCO-mappable, different COCO object
rng = random.Random(0); perm = coco_concepts[:]; rng.shuffle(perm); SHUF = dict(zip(coco_concepts, perm))
class Grab:
    def __init__(s): s.m = None
    def __call__(s, ids, scores):
        if s.m is None: sc = scores[0].float(); s.m = float(torch.logsumexp(sc[Y], 0) - torch.logsumexp(sc[N], 0))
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
A1 = [json.loads(l) for l in open(f"{W}/runs/A1_ancestor_bound/mentions_with_ancestors.jsonl")]
from ground.eval.chair import load_chair_annotations
ann = {a["image_id"]: set(a["gold_objects"]) for a in load_chair_annotations(__import__("pathlib").Path(os.environ["GROUND_DATA"]) / "coco", n=10**9, seed=0, split="dev")}
H = [r for r in A1 if r["halluc"]]; G = [r for r in A1 if not r["halluc"]]; rng2 = random.Random(1); G = rng2.sample(G, min(len(G), len(H)))
data = os.environ["GROUND_DATA"]; files = {}
with zipfile.ZipFile(f"{data}/coco/annotations_trainval2014.zip") as z:
    for im in json.loads(z.read("annotations/instances_train2014.json"))["images"]: files[im["id"]] = im["file_name"]
zimg = zipfile.ZipFile(f"{data}/coco/train2014.zip"); out = open(f"{OUT}/rows.jsonl", "w"); cache_img = {}
for k, r in enumerate(H + G):
    iid = r["image_id"]; img = Image.open(BytesIO(zimg.read(f"train2014/{files[iid]}"))).convert("RGB"); cache = cache_img.setdefault(iid, {})
    S = siblings(r["object"]); Ss = siblings(SHUF.get(r["object"], r["object"]))
    mS = {d: margin(img, d, cache) for d in S}; mSs = {d: margin(img, d, cache) for d in Ss}
    gset = ann.get(iid, set())
    out.write(json.dumps({"image_id": iid, "object": r["object"], "halluc": r["halluc"], "m": r["m"], "siblings": mS, "shuffled_siblings": mSs, "gold": sorted(gset)}) + "\n")
    if (k + 1) % 25 == 0: out.flush(); print(f"  {k+1}/{len(H)+len(G)} {time.time()-t0:.0f}s", flush=True)
out.close()
rows = [json.loads(l) for l in open(f"{OUT}/rows.jsonl")]
def stats(sel, key):
    n = len(sel); has = [r for r in sel if r[key]]; ver = [r for r in has if max(r[key].values()) > 0]
    corr = [r for r in ver if syn2coco.get(max(r[key], key=r[key].get)) in set(r["gold"])]
    return {"n": n, "with_siblings": len(has), "some_sibling_verifies": len(ver), "best_verified_sibling_is_gold": len(corr)}
res = {"halluc_real": stats([r for r in rows if r["halluc"]], "siblings"), "halluc_shuffled": stats([r for r in rows if r["halluc"]], "shuffled_siblings"),
       "gold_real": stats([r for r in rows if not r["halluc"]], "siblings"), "gold_shuffled": stats([r for r in rows if not r["halluc"]], "shuffled_siblings"), "wall_s": time.time() - t0, "DEV_ONLY": True}
json.dump(res, open(f"{OUT}/metrics.json", "w"), indent=1); print(json.dumps(res, indent=1))
