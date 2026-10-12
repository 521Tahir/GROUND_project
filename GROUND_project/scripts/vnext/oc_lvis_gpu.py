"""OntoControl-LVIS GPU jobs (one script, three stages; resumable, append-only jsonl). Same prompts/margins as the COCO OntoControl scripts.
  --stage compile   B2: the plain backbone (TEXT ONLY) reads each question's user rules and lists the objects that count; parsed against the 866 leaves.
  --stage baselines plain backbone, image-prefix KV cache: B0 (name only), B1-rules (KG/Ontology-RAG protocol: the user rules, oracle-retrieved),
                    B1-compiled (reasoner's flat member list).
  --stage leaves    GROUND checkpoint OC_CKPT (or plain backbone with --plain X): verifier margin m and lens e_hat for every leaf needed by the image
                    (true members, shuffled-ontology members, LLM-compiled members, WordNet members).
Outputs under ontocontrol_lvis/: llm_compiled.jsonl, baselines.jsonl, leaves_{OC_CKPT}.jsonl."""
import copy, json, os, re, sys, time, zipfile, argparse, random
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); a = ap.parse_args()
W = os.environ["VNEXT_W"]; O = f"{W}/ontocontrol_lvis"; D = os.environ["GROUND_DATA"]; t0 = time.time()
LEAVES = json.load(open(f"{O}/leaves.json")); QS = [dict(json.loads(l), split=s) for s in ("dev", "test") for l in open(f"{O}/{s}_user.jsonl")]
def art(w): return ("an " if w[0].lower() in "aeiou" else "a ") + w
def ask_text(q): return f'Is there a "{q["category"]}" in the image? Answer yes or no.' if q["family"] in ("L1", "L2") else f"Is there {art(q['category'])} in the image? Answer yes or no."
def rules_text(q):
    if q["family"] == "W": return f'In this task, "{q["category"]}" means any of the following: {", ".join(q["members"])}.'
    r = q["rules"][0]["of"]; return f'In this task, a "{q["category"]}" is any of the following: {", ".join(r)}.'
def compiled_text(q): return f'In this task, "{q["category"]}" means any of the following and nothing else: {", ".join(q["members"])}.'
def key(q): return f"{q['split']}|{q['image_id']}|{q['category']}|{','.join(q['members'])}"
zimg = zipfile.ZipFile(f"{D}/coco/val2014.zip")
def load(q): return Image.open(BytesIO(zimg.read(f"val2014/{q['file']}"))).convert("RGB")
if a.stage in ("compile", "baselines"):
    from ground.models.wrapper import VLM
    from qwen_vl_utils import process_vision_info
    model = VLM("qwen2_5_vl_7b", device="cuda:0"); proc = model.processor; tok = proc.tokenizer
    Y = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("Yes", "yes", " Yes", " yes", "YES")}); N = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("No", "no", " No", " no", "NO")})
if a.stage == "compile":
    out_p = f"{O}/llm_compiled.jsonl"; done = {json.loads(l)["key"] for l in open(out_p)} if os.path.exists(out_p) else set()
    low = {l.lower(): l for l in LEAVES}
    with open(out_p, "a") as f:
        for k, q in enumerate(QS):
            if key(q) in done: continue
            prompt = rules_text(q) + f' Using only this definition, list every kind of object that counts as "{q["category"]}" in this task. Answer with a comma-separated list of object names and nothing else.'
            msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            inp = proc(text=[proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)], return_tensors="pt").to(model.model.device)
            with torch.inference_mode(): o = model.model.generate(**inp, max_new_tokens=96, do_sample=False)
            txt = tok.decode(o[0, inp["input_ids"].shape[1]:], skip_special_tokens=True); tl = txt.lower()
            mem = sorted(low[l] for l in low if re.search(r"(?<![a-z])" + re.escape(l) + r"(?![a-z])", tl))
            f.write(json.dumps({"key": key(q), "raw": txt, "members": mem, "exact": sorted(mem) == sorted(q["members"])}) + "\n")
            if (k + 1) % 200 == 0: f.flush(); print(f"compile {k+1}/{len(QS)} {time.time()-t0:.0f}s", flush=True)
    print("DONE", time.time() - t0); sys.exit()
VEND = None
if a.stage == "baselines":
    VEND = tok.convert_tokens_to_ids("<|vision_end|>"); cache = {"key": None}
    @torch.inference_mode()
    def margin(img, prompt, ik):
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if cache["key"] != ik:
            ims, _ = process_vision_info(msgs); full = proc(text=[text], images=ims, return_tensors="pt").to(model.model.device)
            P = int((full["input_ids"][0] == VEND).nonzero()[-1]) + 1
            out = model.model(input_ids=full["input_ids"][:, :P], attention_mask=full["attention_mask"][:, :P], pixel_values=full["pixel_values"], image_grid_thw=full["image_grid_thw"], use_cache=True)
            cache.update(key=ik, past=out.past_key_values, P=P)
        sfx = tok(text.split("<|vision_end|>", 1)[1], add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.model.device); S = sfx.shape[1]; P = cache["P"]
        lg = model.model(input_ids=sfx, past_key_values=copy.deepcopy(cache["past"]), attention_mask=torch.ones(1, P + S, dtype=torch.long, device=sfx.device), cache_position=torch.arange(P, P + S, device=sfx.device), use_cache=True).logits[0, -1].float()
        return float(torch.logsumexp(lg[Y], 0) - torch.logsumexp(lg[N], 0))
    out_p = f"{O}/baselines.jsonl"; done = {json.loads(l)["key"] for l in open(out_p)} if os.path.exists(out_p) else set()
    QS.sort(key=lambda q: q["image_id"]); img = None; cur = None
    with open(out_p, "a") as f:
        for k, q in enumerate(QS):
            if key(q) in done: continue
            if cur != q["image_id"]: img = load(q); cur = q["image_id"]
            ask = ask_text(q)
            f.write(json.dumps({"key": key(q), "m_B0": margin(img, ask, cur), "m_B1_rules": margin(img, rules_text(q) + " " + ask, cur), "m_B1_compiled": margin(img, compiled_text(q) + " " + ask, cur)}) + "\n")
            if (k + 1) % 200 == 0: f.flush(); print(f"baselines {k+1}/{len(QS)} {time.time()-t0:.0f}s", flush=True)
    print("DONE", time.time() - t0); sys.exit()
if a.stage == "leaves":
    from ground.models.ground_vlm import GroundEval
    from qwen_vl_utils import process_vision_info
    ck = os.environ.get("OC_CKPT", "gx23_s0"); model = GroundEval(os.environ["GROUND_CKPT"] + "/" + ck, device="cuda:0"); gm = model.gm; bb = gm.backbone; proc = model.processor
    Yi, Ni = list(gm._yes_ids), list(gm._no_ids); idx = {n: i for i, n in enumerate(gm.tbox.concepts)}
    VEND = proc.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    perm = LEAVES[:]; random.Random(0).shuffle(perm); SH = dict(zip(LEAVES, perm))
    import collections as _c
    _base = _c.defaultdict(set)
    for _l in LEAVES:
        for _v in {_l.lower(), re.sub(r"\s*\(.*?\)", "", _l).lower().strip()}: _base[_v].add(_l); _base[_v + "s"].add(_l); _base[_v + "es"].add(_l)
    def _lenient(raw):          # identical to scripts/oc_lvis_analyse.py parse(): score every leaf the analysis may use for B2
        out = set()
        for it in re.split(r",|;|\n|\band\b", raw.lower()):
            it = re.sub(r"^(a|an|the)\s+", "", it.strip(" .*-\t")).strip()
            if it in _base: out |= _base[it]
        return out
    llm = {}
    for _ln in open(f"{O}/llm_compiled.jsonl"):
        _r = json.loads(_ln); llm[_r["key"]] = sorted(set(_r["members"]) | _lenient(_r["raw"]))
    need = {}
    for q in QS:
        s = need.setdefault(q["image_id"], (q, set()))[1]; s |= set(q["members"]) | {SH[m] for m in q["members"]} | set(llm.get(key(q), []))
    def tbox_name(l): return l.replace(" ", "_") if l.replace(" ", "_") in idx else (l if l in idx else None)
    @torch.inference_mode()
    def score(img, leaves):
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Is there a cat in the image? Answer yes or no."}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
        full = proc(text=[text], images=ims, return_tensors="pt").to(bb.device); P = int((full["input_ids"][0] == VEND).nonzero()[-1]) + 1
        gm.set_batch_context(full["input_ids"][:, :P]); gm._ctx["grid_thw"] = full["image_grid_thw"][0].tolist(); gm._ctx["prompt"] = None
        out = bb(input_ids=full["input_ids"][:, :P], attention_mask=full["attention_mask"][:, :P], pixel_values=full["pixel_values"], image_grid_thw=full["image_grid_thw"], use_cache=True)
        ab = gm._ctx.get("abox"); e = {l: (float(ab.e_hat(idx[tbox_name(l)], 0.0)) if (ab is not None and tbox_name(l)) else None) for l in leaves}
        past = out.past_key_values; m = {}
        for l in leaves:
            t = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": f"Is there {art(l)} in the image? Answer yes or no."}]}], tokenize=False, add_generation_prompt=True)
            sfx = proc.tokenizer(t.split("<|vision_end|>", 1)[1], add_special_tokens=False, return_tensors="pt")["input_ids"].to(bb.device); S = sfx.shape[1]
            gm._ctx["vis_mask"] = torch.zeros(1, S, dtype=torch.bool, device=bb.device)
            lo = bb(input_ids=sfx, past_key_values=copy.deepcopy(past), attention_mask=torch.ones(1, P + S, dtype=torch.long, device=bb.device), cache_position=torch.arange(P, P + S, device=bb.device), use_cache=True).logits[0, -1].float()
            m[l] = float(torch.logsumexp(lo[Yi], 0) - torch.logsumexp(lo[Ni], 0))
        return m, e
    out_p = f"{O}/leaves_{ck}.jsonl"; done = {}
    if os.path.exists(out_p):
        for l in open(out_p): r = json.loads(l); done.setdefault(r["image_id"], set()).update(r["m"])
    with open(out_p, "a") as f:     # per-leaf resumable: an image may have several records (later ones add leaves); analysis merges them
        for k, (iid, (q, leaves)) in enumerate(sorted(need.items())):
            miss = sorted(set(leaves) - done.get(iid, set()))
            if not miss: continue
            m, e = score(load(q), miss); f.write(json.dumps({"image_id": iid, "m": m, "e_hat": e}) + "\n"); f.flush()
            if (k + 1) % 25 == 0: print(f"leaves {k+1}/{len(need)} {time.time()-t0:.0f}s", flush=True)
    print("DONE", time.time() - t0)
