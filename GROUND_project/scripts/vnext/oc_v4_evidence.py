"""GROUND-V4 evidence extraction on the V4 images (DEV + TEST), resumable, one JSON line per image. Modes (OC_V4_MODE):
  mllm   Qwen2.5-VL-7B yes/no margins with one cached image prefix per image:
           m7_coco  all 80 COCO leaves ("Is there a/an <c> in the image? Answer yes or no.")
           m7_lvis  the LVIS leaves needed by the image's PartialMix-LVIS questions (prompt uses the LVIS name with '_' -> ' ')
           m7_attr  the (colour, COCO leaf) pairs needed by the image's Attr-V4 questions ("Is there a <colour> <c> in the image? ...")
           m7_hypo  the hyponyms of open concepts in the image's PartialMix-H questions (needs ontocontrol/v4/hyponyms_v4.json)
  q3     Qwen3-VL-8B-Instruct margins for the 80 COCO leaves (q3_coco; ablation source)
  det    OWLv2-large (owl_coco with per-class box scores after NMS, owl_tiles 2x2, owl_lvis all 1,203 LVIS names, owl_hypo hyponyms) and
         Grounding-DINO-base (gdino_coco, per-class max score and box scores)
Output: ontocontrol/v4/evidence/<name>.jsonl. Prompts identical across images; greedy-free logit scoring; seeds irrelevant (deterministic)."""
import copy, json, os, sys, time, zipfile, collections
sys_path_dir = __import__("os").path.dirname(__import__("os").path.abspath(__file__)); __import__("sys").path.insert(0, sys_path_dir); import v4_jsonl
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"])
import numpy as np, torch
from PIL import Image
W = os.environ["VNEXT_W"]; OV = f"{W}/ontocontrol/v4"; EVD = f"{OV}/evidence"; os.makedirs(EVD, exist_ok=True); D = os.environ["GROUND_DATA"]; MODE = os.environ["OC_V4_MODE"]
J = json.load(open(f"{OV}/images.json")); IMGS = J["dev"] + J["test"]
if os.environ.get("OC_SMOKE"): IMGS = IMGS[:2]
V = json.load(open(f"{OV}/vocab.json")); COCO, LVIS = V["COCO"], V["LVIS"]
Z = {}
def load_img(i):
    zn = J["zip"][str(i)]
    if zn not in Z: Z[zn] = zipfile.ZipFile(f"{D}/coco/{zn}.zip")
    return Image.open(BytesIO(Z[zn].read(f"{zn}/{J['file'][str(i)]}"))).convert("RGB")
def a_(w): return ("an " if w[0] in "aeiou" else "a ") + w
def done_ids(name):
    p = f"{EVD}/{name}{'_smoke' if os.environ.get('OC_SMOKE') else ''}.jsonl"
    return p, ({json.loads(l)["image_id"] for l in open(v4_jsonl.repair(p))} if os.path.exists(p) else set())
# ---- needs per image (from the frozen question files) ----
def qs(b): return [json.loads(l) for sp in ("dev", "test") for l in open(f"{OV}/{sp}_{b}.jsonl")]
def leaves_of_formula(onto, f, vocab, acc):
    k = next(iter(f))
    if k == "has": leaves_of_obj(onto, f["has"], vocab, acc)
    elif k in ("has_attr", "count", "count_attr"): leaves_of_obj(onto, f[k], vocab, acc)
    elif k == "not": leaves_of_formula(onto, f["not"], vocab, acc)
    elif k == "scene": leaves_of_formula(onto, onto[f["scene"]]["formula"], vocab, acc)
    else: [leaves_of_formula(onto, x, vocab, acc) for x in f[k]]
def leaves_of_obj(onto, x, vocab, acc, seen=()):
    if x in vocab: acc.add(x); return
    if x not in onto or x in seen: return
    for r in onto[x].get("rules", []):
        for o in r.get("of", []): leaves_of_obj(onto, o, vocab, acc, seen + (x,))
def needs_lvis():
    o = json.load(open(f"{OV}/ontology_partialmix_lvis.json"))["ontology"]; need = collections.defaultdict(set)
    for q in qs("partialmix_lvis"):
        acc = set(); f = o[q["category"]]["formula"] if "formula" in o[q["category"]] else {"has": q["category"]}; leaves_of_formula(o, f, set(LVIS), acc); need[q["image_id"]] |= acc
    return need
def needs_attr():
    o = json.load(open(f"{OV}/ontology_attr_v4.json"))["ontology"]; need = collections.defaultdict(set)
    def walk(f, i):
        k = next(iter(f))
        if k in ("has_attr", "count_attr"):
            acc = set(); leaves_of_obj(o, f[k], set(COCO), acc); need[i] |= {f"{f['attr']}|{c}" for c in acc}
        elif k == "not": walk(f["not"], i)
        elif k in ("and", "or"): [walk(x, i) for x in f[k]]
    for q in qs("attr_v4"): walk(o[q["category"]]["formula"], q["image_id"])
    return need
def needs_hypo():
    H = json.load(open(f"{OV}/hyponyms_v4.json")); o = json.load(open(f"{OV}/ontology_partialmix_h.json"))["ontology"]; need = collections.defaultdict(set)
    def objs(f, acc):
        k = next(iter(f))
        if k == "has": acc.add(f["has"])
        elif k == "not": objs(f["not"], acc)
        elif k in ("and", "or"): [objs(x, acc) for x in f[k]]
    for q in qs("partialmix_h"):
        acc = set(); f = o[q["category"]].get("formula") or {"has": q["category"]}; objs(f, acc)
        # include sub-concepts reachable through union operands
        stack = list(acc)
        while stack:
            x = stack.pop()
            for r in o.get(x, {}).get("rules", []):
                for y in r.get("of", []):
                    if y in o and y not in acc: acc.add(y); stack.append(y)
        for x in acc: need[q["image_id"]] |= set(H.get(x, []))
    return need
# =============================== MLLM ===============================
if MODE in ("mllm", "q3"):
    from qwen_vl_utils import process_vision_info
    if MODE == "mllm":
        from ground.models.wrapper import VLM
        vv = VLM("qwen2_5_vl_7b", device="cuda:0"); proc, M = vv.processor, vv.model
    else:
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        proc = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct"); M = Qwen3VLForConditionalGeneration.from_pretrained("Qwen/Qwen3-VL-8B-Instruct", torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval(); import v4_fast_patch_embed; v4_fast_patch_embed.install(M)
    tok = proc.tokenizer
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
    jobs = [("q3_coco", lambda i: {c: LQ(c) for c in COCO})] if MODE == "q3" else [("m7_coco", lambda i: {c: LQ(c) for c in COCO})]
    if MODE == "mllm":
        NL = needs_lvis(); NA = needs_attr()
        jobs += [("m7_lvis", lambda i: {l: LQ(l.replace("_", " ")) for l in sorted(NL.get(i, ()))}),
                 ("m7_attr", lambda i: {k: f"Is there {a_(k.split('|')[0])} {k.split('|')[1]} in the image? Answer yes or no." for k in sorted(NA.get(i, ()))})]
        if os.path.exists(f"{OV}/hyponyms_v4.json"):
            NH = needs_hypo(); jobs.append(("m7_hypo", lambda i: {h: LQ(h) for h in sorted(NH.get(i, ()))}))
    outs = {n: done_ids(n) for n, _ in jobs}; t0 = time.time()
    fhs = {n: open(outs[n][0], "a") for n, _ in jobs}
    for k, i in enumerate(IMGS):
        todo = [(n, fn) for n, fn in jobs if i not in outs[n][1]]
        if not todo: continue
        st = prefill(load_img(i))
        for n, fn in todo:
            fhs[n].write(json.dumps({"image_id": i, "m": {key: ask(st, pr) for key, pr in fn(i).items()}}) + "\n"); fhs[n].flush()
        if (k + 1) % 25 == 0: print(f"{k + 1}/{len(IMGS)} {time.time() - t0:.0f}s", flush=True)
    print("DONE", time.time() - t0)
# =============================== detectors ===============================
if MODE == "det":
    from transformers import Owlv2Processor, Owlv2ForObjectDetection, AutoProcessor, AutoModelForZeroShotObjectDetection
    from torchvision.ops import nms
    oproc = Owlv2Processor.from_pretrained("google/owlv2-large-patch14-ensemble"); omodel = Owlv2ForObjectDetection.from_pretrained("google/owlv2-large-patch14-ensemble").to("cuda:0").eval()
    gid = os.environ.get("OC_GDINO", "IDEA-Research/grounding-dino-base")
    gproc = AutoProcessor.from_pretrained(gid); gmodel = AutoModelForZeroShotObjectDetection.from_pretrained(gid).to("cuda:0").eval()
    TXT = {}
    @torch.inference_mode()
    def text_embeds(names):
        key = tuple(names)
        if key not in TXT:
            embs = []
            for s in range(0, len(names), 256):
                t = oproc(text=[f"a photo of {a_(n)}" for n in names[s:s + 256]], return_tensors="pt", padding="max_length", truncation=True).to("cuda:0")
                e = omodel.owlv2.get_text_features(input_ids=t["input_ids"], attention_mask=t["attention_mask"]); embs.append(e / e.norm(dim=-1, keepdim=True))
            TXT[key] = torch.cat(embs, 0)
        return TXT[key]
    @torch.inference_mode()
    def owl(img, names, boxes=False):
        """image encoded ONCE; every class scored against it (identical arithmetic to Owlv2ForObjectDetection.forward)."""
        pv = oproc(images=img, return_tensors="pt")["pixel_values"].to("cuda:0")
        fm, _ = omodel.image_embedder(pixel_values=pv); b_, h_, w_, d_ = fm.shape; feats = fm.reshape(b_, h_ * w_, d_)
        te = text_embeds(names); logits, _ = omodel.class_predictor(feats, te[None], None); sc_all = torch.sigmoid(logits[0]).float()   # [patches, n]
        out_s = dict(zip(names, sc_all.max(0).values.cpu().tolist())); out_b = {}
        if boxes:
            bx = omodel.box_predictor(feats, fm)[0].float()
            for j, n in enumerate(names):
                sc = sc_all[:, j]; keep = sc >= 0.05
                if keep.sum() == 0: out_b[n] = []; continue
                b = bx[keep]; xyxy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
                k_ = nms(xyxy, sc[keep], 0.5); out_b[n] = sorted([round(float(x), 4) for x in sc[keep][k_].cpu()], reverse=True)[:30]
        return out_s, out_b
    @torch.inference_mode()
    def owl_reference(img, names):
        """slow reference: full forward per 64-class chunk (used only by OC_OWL_CHECK)."""
        out_s = {}
        for s in range(0, len(names), 64):
            chunk = names[s:s + 64]; inp = oproc(text=[[f"a photo of {a_(n)}" for n in chunk]], images=img, return_tensors="pt").to("cuda:0")
            o = omodel(**inp); out_s.update(dict(zip(chunk, torch.sigmoid(o.logits[0]).float().max(0).values.cpu().tolist())))
        return out_s
    if os.environ.get("OC_OWL_CHECK"):
        img = load_img(IMGS[0]); fast, _ = owl(img, COCO); ref = owl_reference(img, COCO)
        print("OWL_CHECK max_abs_diff", max(abs(fast[c] - ref[c]) for c in COCO)); sys.exit(0)
    @torch.inference_mode()
    def gdino(img, names):
        out_s, out_b = {}, {}
        for s in range(0, len(names), 20):
            chunk = names[s:s + 20]; text = ". ".join(chunk) + "."
            inp = gproc(images=img, text=text, return_tensors="pt").to("cuda:0"); o = gmodel(**inp)
            res = gproc.post_process_grounded_object_detection(o, inp.input_ids, threshold=0.05, text_threshold=0.05, target_sizes=[img.size[::-1]])[0]
            labels = res.get("text_labels", res.get("labels")); per = collections.defaultdict(list)
            for sc, lab in zip(res["scores"].cpu().tolist(), labels):
                lab = lab if isinstance(lab, str) else str(lab)
                for n in chunk:
                    if n in lab: per[n].append(round(float(sc), 4))
            for n in chunk: out_s[n] = max(per[n]) if per[n] else 0.0; out_b[n] = sorted(per[n], reverse=True)[:30]
        return out_s, out_b
    names_lvis = [l.replace("_", " ") for l in LVIS]
    H = json.load(open(f"{OV}/hyponyms_v4.json")) if os.path.exists(f"{OV}/hyponyms_v4.json") else {}; HY = sorted({h for hs in H.values() for h in hs})
    jobs = ["owl_coco", "owl_tiles", "owl_lvis", "gdino_coco"] + (["owl_hypo"] if HY else [])
    outs = {n: done_ids(n) for n in jobs}; fhs = {n: open(outs[n][0], "a") for n in jobs}; t0 = time.time()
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
        if "owl_lvis" in todo: s_, _ = owl(img, names_lvis); fhs["owl_lvis"].write(json.dumps({"image_id": i, "s": {l: s_[l.replace("_", " ")] for l in LVIS}}) + "\n")
        if "gdino_coco" in todo: s_, b_ = gdino(img, COCO); fhs["gdino_coco"].write(json.dumps({"image_id": i, "s": s_, "b": b_}) + "\n")
        if "owl_hypo" in todo: s_, _ = owl(img, HY); fhs["owl_hypo"].write(json.dumps({"image_id": i, "s": s_}) + "\n")
        for n in todo: fhs[n].flush()
        if (k + 1) % 25 == 0: print(f"{k + 1}/{len(IMGS)} {time.time() - t0:.0f}s", flush=True)
    print("DONE", time.time() - t0)
