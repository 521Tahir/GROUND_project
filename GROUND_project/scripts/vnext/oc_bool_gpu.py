"""OntoControl-Bool GPU jobs (V1). Modes (OC_BOOL_MODE):
  baselines : Qwen2.5-VL-7B yes/no margins on every DEV/TEST question for
              B0   'Does this image show a "<S>"? Answer yes or no.'
              B1   scene definition + every referenced definition (scene and o1 object rules, oracle retrieval) + question
              B1-c the reasoner's compiled formula over leaves rendered as text + question   -> baselines_{dev,test}_user_{BSFX}.jsonl
  compile   : a language model rewrites each scene concept as a formula over the COCO vocabulary (| & ! parentheses), from the same rule text
              (OC_COMPILER = text LLM, 4-bit; OC_COT=1 step-by-step + self-check, 'ANSWER: <formula>')       -> llm_compiled_bool{_32b}{_cot}.json
  direct    : image + B1 rule text + question, step by step, 'Final answer: yes|no' (Qwen2.5-VL-7B; OC_VLM32=1 for 32B), pre-registered TEST subset
              of 800 stratified by family                                                                      -> direct_cot_bool{_vl32b}.jsonl
Prompts are fixed before any result on this benchmark was seen."""
import json, os, re, sys, time, zipfile, random, collections
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
from PIL import Image
W = os.environ["VNEXT_W"]; O = os.environ.get("OC_ODIR") or f"{W}/ontocontrol"; BSFX = os.environ.get("OC_BOOL_SFX", "bool"); D = os.environ["GROUND_DATA"]; MODE = os.environ["OC_BOOL_MODE"]; t0 = time.time()
U = json.load(open(f"{O}/user_ontology_{BSFX}.json")); OBJ = {k: v for k, v in U.items() if not v.get("scene")}
src = open(os.path.join(os.environ["GROUND_ROOT"], "scripts/vnext/oc_baselines.py")).read()
ns = {}; exec(src[src.index("def a(w)"):src.index("def compiled_text")], ns); a, rules_text = ns["a"], ns["rules_text"]
COCO = sorted(json.loads(open(f"{W}/ontocontrol/leafscores_fast_gx23_s0.jsonl").readline())["m"])   # the 80 COCO classes; fixed file, independent of OC_ODIR
def obj_name(c): return a(c) if c not in OBJ else f'a "{c}"'
def phrase(phi):
    k = next(iter(phi))
    if k == "has": return f"contains {obj_name(phi['has'])}"
    if k == "not": return f"does not contain {obj_name(phi['not']['has']).replace('a ', 'any ', 1).replace('an ', 'any ', 1)}" if "has" in phi["not"] else f"does not satisfy ({phrase(phi['not'])})"
    if k == "and": return ", and ".join(phrase(x) for x in phi["and"])
    if k == "or": return "either " + " or ".join(phrase(x) for x in phi["or"])
    if k == "scene": return f'shows a "{phi["scene"]}"'
def refs(phi, acc):
    k = next(iter(phi))
    if k in ("and", "or"): [refs(x, acc) for x in phi[k]]
    elif k == "not": refs(phi["not"], acc)
    elif k == "scene": acc.append(("scene", phi["scene"]))
    elif k == "has" and phi["has"] in OBJ: acc.append(("obj", phi["has"]))
    return acc
def scene_rules(S, seen=None, oseen=None):
    seen = seen if seen is not None else set(); oseen = oseen if oseen is not None else set()     # oseen: object definitions already stated (shared)
    if S in seen: return []
    seen.add(S); out = [f'In this task, an image shows a "{S}" if and only if it {phrase(U[S]["formula"])}.']; objs = []
    for kind, x in refs(U[S]["formula"], []):
        if kind == "scene": out += scene_rules(x, seen, oseen)
        else: objs.append(x)
    for x in objs: out += rules_text(x, OBJ, oseen)
    return out
def leafset(c): return sorted(OBJ[c]["members"]) if c in OBJ else [c]
def compiled_phrase(phi):
    k = next(iter(phi))
    if k == "has": return "contains at least one of: " + ", ".join(leafset(phi["has"]))
    if k == "not": return ("contains none of: " + ", ".join(leafset(phi["not"]["has"]))) if "has" in phi["not"] else f"does not satisfy ({compiled_phrase(phi['not'])})"
    if k == "and": return "; and ".join(compiled_phrase(x) for x in phi["and"])
    if k == "or": return "either (" + ") or (".join(compiled_phrase(x) for x in phi["or"]) + ")"
    if k == "scene": return "(" + compiled_phrase(U[phi["scene"]]["formula"]) + ")"
def compiled_text(S): return f'In this task, an image shows a "{S}" if and only if it {compiled_phrase(U[S]["formula"])}.'
ASK = lambda S: f'Does this image show a "{S}"? Answer yes or no.'
class _Zips:                                    # V2: images may come from train2014 or val2014 (q["zip"]); default train2014
    def __init__(self, D): self.D, self.z = D, {}
    def read(self, q):
        zn = q.get("zip", "train2014")
        if zn not in self.z: self.z[zn] = zipfile.ZipFile(f"{self.D}/coco/{zn}.zip")
        return self.z[zn].read(f"{zn}/{q['file']}")
ZIPS = _Zips(D)
def load(split): return [json.loads(l) for l in open(f"{O}/{split}_user_{BSFX}.jsonl")]
def subset(qs):      # pre-registered: 800 TEST questions stratified by family, fixed seed string
    st = collections.defaultdict(list)
    for q in qs: st[q["family"]].append(q)
    sel = []
    for k, v in sorted(st.items()): sel += random.Random(f"boolsubset|{k}").sample(v, min(len(v), round(800 * len(v) / len(qs))))
    return sel
if MODE == "baselines":
    V32 = bool(os.environ.get("OC_VLM32"))
    if V32:   # V2 (after review): Qwen2.5-VL-32B-Instruct, 4-bit NF4, same prompts and margin, pre-registered-style subsets (TEST 800, DEV 500)
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
        class _VM: pass
        model = _VM(); model.processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-32B-Instruct")
        model.model = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-32B-Instruct", device_map={"": "cuda:0"}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
    else:
        from ground.models.wrapper import VLM
        model = VLM("qwen2_5_vl_7b", device="cuda:0")
    tok = model.processor.tokenizer
    Y = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("Yes", "yes", " Yes", " yes", "YES")}); N = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("No", "no", " No", " no", "NO")})
    ns2 = {"model": model, "tok": tok, "Y": Y, "N": N, "torch": torch}; exec(src[src.index("import copy"):src.index('D = os.environ["GROUND_DATA"]')], ns2); margin = ns2["margin"]
    for split in ("dev", "test"):
        out_p = f"{O}/baselines_{split}_user_{BSFX}" + ("_vl32b" if V32 else "") + ".jsonl"; done = {(json.loads(l)["image_id"], json.loads(l)["category"]) for l in open(out_p)} if os.path.exists(out_p) else set()
        QS_ = load(split)
        if V32:
            if split == "test": QS_ = subset(QS_)
            else:
                _st = collections.defaultdict(list)
                for q in QS_: _st[q["family"]].append(q)
                QS_ = [q for k_, v_ in sorted(_st.items()) for q in random.Random(f"booldevsubset|{k_}").sample(v_, min(len(v_), round(500 * len(v_) / len(QS_))))]
        with open(out_p, "a") as f:
            for k, q in enumerate(QS_):
                if (q["image_id"], q["category"]) in done: continue
                img = Image.open(BytesIO(ZIPS.read(q))).convert("RGB"); S = q["category"]; rec = dict(q)
                for fld, p in (("B0", ASK(S)), ("B1_rules", " ".join(scene_rules(S)) + " " + ASK(S)), ("B1_compiled", compiled_text(S) + " " + ASK(S))):
                    torch.cuda.synchronize(); t1 = time.time(); rec["m_" + fld] = margin(img, p, q["image_id"]); torch.cuda.synchronize(); rec["s_" + fld] = time.time() - t1
                f.write(json.dumps(rec) + "\n")
                if (k + 1) % 200 == 0: f.flush(); print(split, k + 1, f"{time.time()-t0:.0f}s", flush=True)
elif MODE == "compile":
    C = os.environ.get("OC_COMPILER"); COT = os.environ.get("OC_COT")
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if C:
        tk = AutoTokenizer.from_pretrained(C); lm = AutoModelForCausalLM.from_pretrained(C, device_map={"": "cuda:0"}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
        def gen(prompt, n):
            ids = tk.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt").to(lm.device)
            with torch.inference_mode(): o = lm.generate(ids, max_new_tokens=n, do_sample=False)
            return tk.decode(o[0, ids.shape[1]:], skip_special_tokens=True), int(o.shape[1] - ids.shape[1])
    else:
        from ground.models.wrapper import VLM
        v = VLM("qwen2_5_vl_7b", device="cuda:0")
        def gen(prompt, n):
            text = v.processor.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": prompt}]}], tokenize=False, add_generation_prompt=True)
            inp = v.processor(text=[text], return_tensors="pt").to(v.model.device)
            with torch.inference_mode(): o = v.model.generate(**inp, max_new_tokens=n, do_sample=False)
            return v.processor.tokenizer.decode(o[0, inp["input_ids"].shape[1]:], skip_special_tokens=True), int(o.shape[1] - inp["input_ids"].shape[1])
    T_LOAD = time.time() - t0; res = {}
    out_name = f"{O}/llm_compiled_{BSFX}" + ("_32b" if C else "") + ("_cot" if COT else "") + ".json"; todo = [k for k, v in U.items() if v.get("scene")]
    RETRY = os.environ.get("OC_RETRY_TRUNC_AT")   # V2: re-generate ONLY compiles that reached the earlier cap (greedy -> identical to a full re-run); overlay file *_retry.json
    if RETRY:
        prev = json.load(open(out_name)); todo = [k[5:] for k, v in prev.items() if (v.get("gen_tokens") or 0) >= int(RETRY)]; out_name = out_name.replace(".json", "_retry.json")
    for S in todo:
        base = (" ".join(scene_rules(S)) + f' Using only these definitions (they may differ from the usual meaning of the words), rewrite "shows a {S}" as a logical formula over '
                f"the following vocabulary, where an item name means 'the image contains at least one such object'. Use only vocabulary items, & (and), | (or), ! (not) and parentheses. "
                f"Vocabulary: {', '.join(COCO)}.")
        prompt = base + (" Think step by step: expand every category defined in terms of other categories, apply every removal and addition, then check the formula against each definition once more. Finish with one line of the form 'ANSWER: <formula>'."
                         if COT else " Answer with one line of the form 'ANSWER: <formula>' and nothing else.")
        torch.cuda.synchronize(); t1 = time.time(); raw, ntok = gen(prompt, int(os.environ.get("OC_MAXTOK", 1200 if COT else 300))); torch.cuda.synchronize()
        res[f"user:{S}"] = {"raw": raw.split("ANSWER:")[-1].strip() if "ANSWER:" in raw else raw.strip(), "full": raw, "gen_s": time.time() - t1, "gen_tokens": ntok, "family": U[S]["family"]}
        print(S, res[f"user:{S}"]["raw"][:160], flush=True)
    json.dump(res, open(out_name, "w"), indent=1); print("DONE", time.time() - t0, "LOAD", T_LOAD)
elif MODE == "direct":
    from qwen_vl_utils import process_vision_info
    if os.environ.get("OC_VLM32"):
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
        proc = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-32B-Instruct")
        mdl = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-32B-Instruct", device_map={"": "cuda:0"}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
    else:
        from ground.models.wrapper import VLM
        v = VLM("qwen2_5_vl_7b", device="cuda:0"); proc, mdl = v.processor, v.model
    qs = subset(load("test")); json.dump([[q["image_id"], q["category"]] for q in qs], open(f"{O}/direct_cot_subset_{BSFX}.json", "w"))
    out_p = f"{O}/direct_cot_{BSFX}" + ("_vl32b" if os.environ.get("OC_VLM32") else "") + ".jsonl"
    done = {(json.loads(l)["image_id"], json.loads(l)["category"]) for l in open(out_p)} if os.path.exists(out_p) else set()
    MAXTOK = int(os.environ.get("OC_MAXTOK", 384))
    if os.environ.get("OC_RETRY_TRUNC"):   # V1: re-generate only outputs that hit the 384-token cap (greedy: identical to a full re-run)
        trunc = {(r["image_id"], r["category"]) for r in map(json.loads, open(out_p)) if r["gen_tokens"] >= int(os.environ.get("OC_RETRY_TRUNC_AT", 384))}   # V2: cap of the original run
        qs = [q for q in qs if (q["image_id"], q["category"]) in trunc]; out_p = out_p.replace(".jsonl", "_retry.jsonl")
        done = {(json.loads(l)["image_id"], json.loads(l)["category"]) for l in open(out_p)} if os.path.exists(out_p) else set()
    if os.environ.get("OC_SHARD"):   # V2: split the remaining questions across GPUs; per-shard files merged afterwards (greedy -> identical outputs)
        _i, _n = map(int, os.environ["OC_SHARD"].split("/")); qs = [q for k_, q in enumerate(qs) if k_ % _n == _i]; out_p = out_p.replace(".jsonl", f"_shard{_i}.jsonl")
        done |= {(json.loads(l)["image_id"], json.loads(l)["category"]) for l in open(out_p)} if os.path.exists(out_p) else set()
    with open(out_p, "a") as f:
        for k, q in enumerate(qs):
            if (q["image_id"], q["category"]) in done: continue
            img = Image.open(BytesIO(ZIPS.read(q))).convert("RGB"); S = q["category"]
            prompt = (" ".join(scene_rules(S)) + f' Does this image show a "{S}"? Use only the definitions above, even if they differ from the usual meaning of the words. '
                      "Think step by step: check each condition of the definition against the image, then finish with exactly 'Final answer: yes' or 'Final answer: no'.")
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
            inp = proc(text=[text], images=ims, return_tensors="pt").to(mdl.device); t1 = time.time()
            with torch.inference_mode(): o = mdl.generate(**inp, max_new_tokens=MAXTOK, do_sample=False)
            gen_ = o[0, inp["input_ids"].shape[1]:]; txt = proc.tokenizer.decode(gen_, skip_special_tokens=True)
            m = re.findall(r"final answer\s*[:\-]?\s*\**\s*(yes|no)", txt.lower()); ans = (m[-1] == "yes") if m else None
            f.write(json.dumps({"image_id": q["image_id"], "category": S, "gold": q["gold"], "family": q["family"], "answer": ans, "text": txt, "gen_tokens": int(gen_.shape[0]), "seconds": time.time() - t1}) + "\n"); f.flush()
            if (k + 1) % 100 == 0: f.flush(); print(f"{k+1}/{len(qs)} {time.time()-t0:.0f}s", flush=True)
print("DONE", time.time() - t0)
