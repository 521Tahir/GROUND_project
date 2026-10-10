"""VNB1 (Stage B, DEV selection set; protocol methodology_candidates/C2_B1_PROTOCOL.json, registered before this run).
Captions: CHAIRDEV3 (gx23_s0 config B, seed 3, n=300). Mention margins m(C): Cursor chairdev3_mentions.jsonl (same verifier: gx23_s0, prompt
'Is there a <obj> in the image? Answer yes or no.', LM margin). New GPU work: verifier margins of T-Box siblings (real and shuffled) for mentions
with m(C) < max(cutoffs). Arms per cutoff: base, delete-only, delete+repair(real), delete+repair(shuffled). Text edit on the lowercased word
sequence (identical to the deletion rule's tokenisation), article a/an adjusted on repair. Metrics: official chair_scores + object P/R/F1."""
import json, os, random, re, sys, time, zipfile
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
from PIL import Image
from ground.models.ground_vlm import GroundEval
from ground.ontology.store import TBox
from ground.eval.chair import COCO_SYNONYMS, chair_scores, extract_coco_objects
W = os.environ["VNEXT_W"]; OUT = f"{W}/runs/B1_verify_repair"; os.makedirs(OUT, exist_ok=True); t0 = time.time()
P = json.load(open(f"{W}/methodology_candidates/C2_B1_PROTOCOL.json")); CUTS = P["rule"]["cutoffs"]; RTH = P["rule"]["r"]
MENT = {json.loads(l)["image_id"]: json.loads(l) for l in open("/home/tahirahmad/GROUND_Code-Cursor/experiments/ground_recovery_vnext_20261009T0532Z/chairdev3_mentions.jsonl")}
model = GroundEval(os.environ["GROUND_CKPT"] + "/gx23_s0", device="cuda:0"); gm = model.gm; Y, N = gm._yes_ids, gm._no_ids
tb = TBox.load(os.environ["GROUND_CKPT"] + "/geometry_v23_s0/tbox_train_pruned.json"); names = tb.concepts; idx = {n: i for i, n in enumerate(names)}
par, chi = {}, {}
for a, b in map(tuple, tb.sub): par.setdefault(a, []).append(b); chi.setdefault(b, []).append(a)
syn2coco = {w: o for o, ws in COCO_SYNONYMS.items() for w in [o] + list(ws)}
coco = sorted(o for o in COCO_SYNONYMS if o in idx); rng = random.Random(0); perm = coco[:]; rng.shuffle(perm); SHUF = dict(zip(coco, perm))
def sibs(o):
    c = idx.get(o)
    if c is None: return []
    return sorted({syn2coco[names[x]] for p in par.get(c, []) for x in chi.get(p, []) if x != c and names[x] in syn2coco and syn2coco[names[x]] != o})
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
def words(t): return re.findall(r"[a-z]+", t.lower())
def edit(text, actions):
    """actions: {coco_obj: None (delete) | replacement coco name}"""
    toks = words(text); phrases = []
    for obj, rep in actions.items():
        for syn in [obj] + list(COCO_SYNONYMS.get(obj, [])): phrases.append((syn.split(), obj, rep))
    phrases.sort(key=lambda p: -len(p[0])); out = []; i = 0
    while i < len(toks):
        hit = None
        for ph, obj, rep in phrases:
            if toks[i:i + len(ph)] == ph: hit = (len(ph), rep); break
        if hit:
            L, rep = hit
            if rep is not None:
                if out and out[-1] in ("a", "an"): out[-1] = "an" if rep[0] in "aeiou" else "a"
                out += rep.split()
            i += L
        else: out.append(toks[i]); i += 1
    return " ".join(out)
data = os.environ["GROUND_DATA"]; files = {}
with zipfile.ZipFile(f"{data}/coco/annotations_trainval2014.zip") as z:
    for im in json.loads(z.read("annotations/instances_train2014.json"))["images"]: files[im["id"]] = im["file_name"]
zimg = zipfile.ZipFile(f"{data}/coco/train2014.zip")
recs = []; cmax = max(CUTS)
for k, (iid, r) in enumerate(MENT.items()):
    low = [m for m in r["mentions"] if m["margin"] < cmax]; sib_m, shf_m = {}, {}
    if low:
        img = Image.open(BytesIO(zimg.read(f"train2014/{files[iid]}"))).convert("RGB"); cache = {}
        mentioned = {m["object"] for m in r["mentions"]}
        for m in low:
            o = m["object"]
            sib_m[o] = {d: margin(img, d, cache) for d in sibs(o) if d not in mentioned}
            shf_m[o] = {d: margin(img, d, cache) for d in sibs(SHUF.get(o, o)) if d not in mentioned and d != o}
    recs.append({"image_id": iid, "caption": r["caption"], "gold": r["gold_objects"], "mentions": r["mentions"], "sib": sib_m, "shuf": shf_m})
    if (k + 1) % 50 == 0: print(f"  {k+1}/{len(MENT)} {time.time()-t0:.0f}s", flush=True)
json.dump(recs, open(f"{OUT}/records.json", "w"))
def prf(caps, golds):
    tp = fp = fn = 0
    for c, g in zip(caps, golds):
        o = extract_coco_objects(c); g = set(g); tp += len(o & g); fp += len(o - g); fn += len(g - o)
    P_ = tp / max(tp + fp, 1); R_ = tp / max(tp + fn, 1); return P_, R_, 2 * P_ * R_ / max(P_ + R_, 1e-9)
res = {}; golds = [r["gold"] for r in recs]
for cut in CUTS:
    arms = {"base": [], "delete": [], "repair_real": [], "repair_shuffled": []}; nrep = {"repair_real": 0, "repair_shuffled": 0}
    for r in recs:
        low = [m["object"] for m in r["mentions"] if m["margin"] < cut]
        arms["base"].append(" ".join(words(r["caption"]))); arms["delete"].append(edit(r["caption"], {o: None for o in low}))
        for arm, key in (("repair_real", "sib"), ("repair_shuffled", "shuf")):
            act = {}
            for o in low:
                cand = {d: v for d, v in r[key].get(o, {}).items() if v > RTH}
                act[o] = max(cand, key=cand.get) if cand else None; nrep[arm] += act[o] is not None
            arms[arm].append(edit(r["caption"], act))
    row = {}
    for arm, caps in arms.items():
        cs = chair_scores(caps, [set(g) for g in golds]); P_, R_, F_ = prf(caps, golds)
        row[arm] = {"chair_s": round(100 * cs["chair_s"], 2), "chair_i": round(100 * cs["chair_i"], 2), "objects_per_caption": round(cs["objects_per_caption"], 3), "object_precision": round(100 * P_, 2), "object_recall": round(100 * R_, 2), "object_f1": round(100 * F_, 2), "words": round(sum(len(c.split()) for c in caps) / len(caps), 1), "n_repairs": nrep.get(arm)}
    res[str(cut)] = row
    json.dump({k: v for k, v in arms.items()}, open(f"{OUT}/captions_cut{cut}.json", "w"))
res["n"] = len(recs); res["wall_s"] = time.time() - t0; res["DEV_ONLY"] = True
json.dump(res, open(f"{OUT}/metrics.json", "w"), indent=1); print(json.dumps(res, indent=1))
