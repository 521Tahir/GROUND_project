"""GROUND V3 POST-HOC baseline (added after the confirmatory analysis, in response to an internal review): REASONING-ONLY.
The language model receives NO image. It receives the task's definitions (exactly the B1 rule text for Bool-V3; the B1-c-open definitions for
PartialMix) plus GROUND-ONTO V3's own banded leaf decisions for the image, rendered as text:
  'Visual evidence for this image, over the 80 COCO object types: present: ...; uncertain: ...; every other object type is absent.'
so perception is identical to GROUND-ONTO V3 and only the reasoning differs. Scoring as in the in-context baselines:
  binary margin = logsumexp(yes first-tokens) - logsumexp(no first-tokens);  three-way (PartialMix) = logsumexp scores for yes / no / unknown.
Models (OC_REASONER): 'vl7b' = Qwen2.5-VL-7B-Instruct used text-only (bf16); '32b' = Qwen2.5-32B-Instruct (4-bit NF4).
Input: ontocontrol/v3/leaf_decisions_v3.json (GROUND_V3/code/evaluation/v3_export_decisions.py). Output: ontocontrol/v3/reason_{model}.jsonl (resumable)."""
import json, os, sys, time
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
W = os.environ["VNEXT_W"]; OV = f"{W}/ontocontrol/v3"; R = os.environ.get("OC_REASONER", "vl7b"); t0 = time.time()
os.environ.setdefault("OC_ODIR", OV); os.environ.setdefault("OC_BOOL_SFX", "boolv3"); os.environ.setdefault("OC_BOOL_MODE", "none")
HERE = os.path.dirname(os.path.abspath(__file__))
bsrc = open(f"{HERE}/oc_bool_gpu.py").read(); NB = {"__file__": f"{HERE}/oc_bool_gpu.py"}; exec(bsrc[:bsrc.index('if MODE == "baselines"')], NB)
psrc = open(f"{HERE}/oc_v3_partial.py").read(); NP = {"json": json, "OV": OV}; exec(psrc[psrc.index("PM = json.load"):psrc.index("@torch.inference_mode()")], NP)
COCO = NB["COCO"]; DEC = json.load(open(f"{OV}/leaf_decisions_v3.json"))["decisions"]
def evidence(i, bench):
    d = DEC[str(i)][bench]; pres = [c for c in COCO if d[c] == "T"]; unc = [c for c in COCO if d[c] == "U"]
    return ("Visual evidence for this image, over the 80 COCO object types: present: " + (", ".join(pres) or "none") + "; uncertain: " + (", ".join(unc) or "none")
            + "; every other object type is absent. Use only this evidence and the definitions below; the image itself is not shown.")
if R == "32b":
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-32B-Instruct")
    mdl = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-32B-Instruct", device_map={"": "cuda:0"}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
    def ids_of(text): return tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, return_tensors="pt").to(mdl.device)
else:
    from ground.models.wrapper import VLM
    v = VLM("qwen2_5_vl_7b", device="cuda:0"); mdl = v.model; tok = v.processor.tokenizer
    def ids_of(text):
        t = v.processor.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": text}]}], tokenize=False, add_generation_prompt=True)
        return v.processor(text=[t], return_tensors="pt")["input_ids"].to(mdl.device)
def first_ids(words): return sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in words})
YS = first_ids(("Yes", "yes", " Yes", " yes", "YES")); NS = first_ids(("No", "no", " No", " no", "NO")); US = first_ids(("Unknown", "unknown", " Unknown", " unknown", "UNKNOWN"))
assert not (set(US) & (set(YS) | set(NS)))
@torch.inference_mode()
def scores(text):
    lg = mdl(input_ids=ids_of(text)).logits[0, -1].float(); f = lambda ids: float(torch.logsumexp(lg[ids], 0)); return f(YS), f(NS), f(US)
out_p = f"{OV}/reason_{R}.jsonl"; done = {(json.loads(l)["bench"], json.loads(l)["image_id"], json.loads(l)["category"]) for l in open(out_p)} if os.path.exists(out_p) else set()
Q = [("partialmix", sp, json.loads(l)) for sp in ("dev", "test") for l in open(f"{OV}/{sp}_user_partialmix.jsonl")] + \
    [("boolv3", sp, json.loads(l)) for sp in ("dev", "test") for l in open(f"{OV}/{sp}_user_boolv3.jsonl")]
if R == "32b":   # 32B reasoner: fixed stratified subsets (DEV 500 / TEST 800 per benchmark, by gold state), as for the earlier 32B baselines
    import random, collections
    def strat(qs, n, key, seed):
        st = collections.defaultdict(list)
        for x in qs: st[key(x)].append(x)
        return [x for k_, v_ in sorted(st.items()) for x in random.Random(f"{seed}|{k_}").sample(v_, min(len(v_), round(n * len(v_) / len(qs))))]
    Q = [x for b in ("partialmix", "boolv3") for sp, n in (("dev", 500), ("test", 800))
         for x in strat([y for y in Q if y[0] == b and y[1] == sp], n, lambda y: str(y[2].get("gold3", y[2].get("gold"))), f"reason32|{b}|{sp}")]
if os.environ.get("OC_SMOKE"): Q = Q[:3] + Q[-3:]; out_p = out_p.replace(".jsonl", "_smoke.jsonl"); done = set()
with open(out_p, "a") as fh:
    for k, (b, sp, q) in enumerate(Q):
        if (b, q["image_id"], q["category"]) in done: continue
        ev = evidence(q["image_id"], b); t1 = time.time(); rec = {"bench": b, "split": sp, "image_id": q["image_id"], "category": q["category"]}
        if b == "partialmix":
            dfn, ask = NP["definition"](q["category"]); ask = ask.replace("Does this image", "Does the image")
            yb, nb, _ = scores(ev + " " + dfn + " " + ask + NP["BIN"]); y3, n3, u3 = scores(ev + " " + dfn + " " + ask + NP["TRI"])
            rec.update({"m_bin": yb - nb, "tri": {"yes": y3, "no": n3, "unknown": u3}})
        else:
            S = q["category"]; yb, nb, _ = scores(ev + " " + " ".join(NB["scene_rules"](S)) + " " + NB["ASK"](S).replace("Does this image", "Does the image")); rec["m_bin"] = yb - nb
        rec["seconds"] = time.time() - t1; fh.write(json.dumps(rec) + "\n"); fh.flush()
        if (k + 1) % 500 == 0: print(f"{k + 1}/{len(Q)} {time.time() - t0:.0f}s", flush=True)
print("DONE", time.time() - t0)
