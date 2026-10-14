"""GROUND V3 Phase 7: complete primary-pipeline cost, measured end to end (not composed). One process, one card (shared with another user's
job that we do not control: contention is reported as a caveat). 20 V2 fresh DEV images; o1/o2/WordNet/Open-Images/o1-misleading ontologies,
the o1 30-edit stream and Bool-V2 concepts. GPU-synchronised wall clock per request; we report median and p95 over requests.

GROUND-ONTO V3 full pipeline per request = image read/decode + preprocessing + image prefill (7B) + MLLM leaf queries for the leaves the request
needs (cache misses only) + OWLv2 on the image (once per image, cached; all 80 leaf texts) + A4-plain calibration + banded decisions +
compilation (incremental where applicable) + exact evaluation (SAT where needed) + certificate generation + certificate verification (Z3).
Variants: 'mllm_only' (no OWLv2, calibrated on the MLLM margin only) and 'full' (two-source, the deployed confirmatory pipeline).
Baselines: B1-c in context (7B, prefill included, one forward per question), direct CoT 7B (1,024 tokens), and B2-32B-CoT compilation
(text-only Qwen2.5-32B-Instruct 4-bit, 900 tokens) per category / per edited category; the evidence for B2 is identical to GROUND-ONTO's.
Workloads:
  W1 1 image x 1 question   W2 1 image x 10 questions   W3 5 ontologies x 10 questions   W4 30 ontology versions x 10 questions
  W5 cold cache (all 80 leaves) vs warm-cache query      W6 half the needed leaves cached  W7 one newly introduced leaf
  W8 large non-unate formula (30 leaves, most undetermined) exact SAT evaluation + certificate
  W9 certificate-heavy: 50 certificates (generate + verify) per image
  W10 online evidence acquisition for 10 Bool-V2 concepts per image: DEV-prevalence order vs proof-guided (real GPU leaf queries)
Output: ontocontrol/v3/COST_V3.json (+ per-request raw timings)."""
import copy, json, os, sys, time, zipfile, random, statistics
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"]); sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V3/code")
import numpy as np, torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from ground_onto.compiler import Compiler
from ground_onto.decide import decide, concept_formula, eval3, _miss_leaf
from ground_onto.certificate import make_certificate, verify
from ground_onto.exact_sat import exact_value
from ground_onto.semantics import T, F, U
W = os.environ["VNEXT_W"]; O = f"{W}/ontocontrol"; D = os.environ["GROUND_DATA"]; J = json.load(open(f"{O}/v2/images.json"))
IMGS = J["dev"][:2] if os.environ.get("OC_SMOKE") else J["dev"][:20]; zf = zipfile.ZipFile(f"{D}/coco/val2014.zip")
def sync(): torch.cuda.synchronize()
def load_img(i): return Image.open(BytesIO(zf.read(f"val2014/{J['file'][str(i)]}"))).convert("RGB")
# ---- A4-plain calibrator (identical recipe to v2_heldout.py; historical DEV) ----
V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; _hs = open(V2 + "/code/evaluation/v2_heldout.py").read(); H = {}
exec(_hs[:_hs.index("# ---------------- fresh evidence ----------------")], H)
LEAVES = H["LEAVES"]; pooled = H["pooled"]; OFF = H["OFF"]; GOLD = H["GOLD"]
def calib(m, d):
    z = float(np.array([m, d, 1.0]) @ pooled)
    return z
def p_full(c, m, d):
    z = calib(m, d)
    if c in OFF: z = float(np.array([z, 1.0]) @ OFF[c])
    return 1 / (1 + np.exp(-z))
def p_mllm(m): return 1 / (1 + np.exp(-m))
band = json.load(open(V2 + "/results/TABLE_DATA/heldout.json"))["Retail-CLOSED"]["v2_rule"]; LO, HI = band["lo"], band["hi"]
def dec_of(p): return T if p > HI else F if p <= LO else U
# ---- models ----
from ground.models.wrapper import VLM
sync(); t0 = time.time(); v = VLM("qwen2_5_vl_7b", device="cuda:0"); proc, M = v.processor, v.model; sync(); LOAD7 = time.time() - t0; tok = proc.tokenizer
YS = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("Yes", "yes", " Yes", " yes", "YES")}); NS = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("No", "no", " No", " no", "NO")})
VEND = tok.convert_tokens_to_ids("<|vision_end|>")
from transformers import Owlv2Processor, Owlv2ForObjectDetection
sync(); t0 = time.time(); oproc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble"); omodel = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").to("cuda:0").eval(); sync(); LOADOWL = time.time() - t0
CALLS = {"mllm_prefill": 0, "mllm_leaf": 0, "mllm_question": 0, "owl": 0, "mllm_generate": 0}
@torch.inference_mode()
def prefill(img):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "x"}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
    full = proc(text=[text], images=ims, return_tensors="pt").to(M.device); P = int((full["input_ids"][0] == VEND).nonzero()[-1]) + 1
    out = M(input_ids=full["input_ids"][:, :P], attention_mask=full["attention_mask"][:, :P], pixel_values=full["pixel_values"], image_grid_thw=full["image_grid_thw"], use_cache=True)
    CALLS["mllm_prefill"] += 1; return (out.past_key_values, P, img)
@torch.inference_mode()
def ask(st, prompt, kind="mllm_leaf"):
    past, P, img = st
    t_ = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}], tokenize=False, add_generation_prompt=True)
    sfx = tok(t_.split("<|vision_end|>", 1)[1], add_special_tokens=False, return_tensors="pt")["input_ids"].to(M.device); S = sfx.shape[1]
    lg = M(input_ids=sfx, past_key_values=copy.deepcopy(past), attention_mask=torch.ones(1, P + S, dtype=torch.long, device=sfx.device), cache_position=torch.arange(P, P + S, device=sfx.device), use_cache=True).logits[0, -1].float()
    CALLS[kind] += 1; return float(torch.logsumexp(lg[YS], 0) - torch.logsumexp(lg[NS], 0))
@torch.inference_mode()
def owl(img):
    texts = [f"a photo of a {c}" for c in LEAVES]; sc = {}
    for i in range(0, len(texts), 64):
        inp = oproc(text=[texts[i:i + 64]], images=img, return_tensors="pt").to("cuda:0"); s = torch.sigmoid(omodel(**inp).logits[0]).max(0).values.float().cpu().tolist(); sc.update(dict(zip(LEAVES[i:i + 64], s)))
    CALLS["owl"] += 1; return sc
@torch.inference_mode()
def b1c_question(img, prompt):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    t_ = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
    inp = proc(text=[t_], images=ims, return_tensors="pt").to(M.device); lg = M(**inp).logits[0, -1].float(); CALLS["mllm_question"] += 1
    return float(torch.logsumexp(lg[YS], 0) - torch.logsumexp(lg[NS], 0))
@torch.inference_mode()
def cot(img, prompt, n=1024):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    t_ = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
    inp = proc(text=[t_], images=ims, return_tensors="pt").to(M.device); o = M.generate(**inp, max_new_tokens=n, do_sample=False); CALLS["mllm_generate"] += 1
    return int(o.shape[1] - inp["input_ids"].shape[1])
def a_(w): return ("an " if w[0] in "aeiou" else "a ") + w
LEAFQ = lambda c: f"Is there {a_(c)} in the image? Answer yes or no."
def timed(fn):
    sync(); t = time.perf_counter(); r = fn(); sync(); return time.perf_counter() - t, r
# ---- the GROUND-ONTO V3 request pipeline ----
class Session:
    """per-image evidence cache: margins (MLLM) and detector scores; prefill state kept for the session"""
    def __init__(self, img_id, two_source):
        self.img_id = img_id; self.two = two_source; self.m = {}; self.d = None; self.st = None; self.img = None
    def evidence(self, leaves):
        if self.img is None: self.img = load_img(self.img_id)
        miss = [c for c in leaves if c not in self.m]
        if miss and self.st is None: self.st = prefill(self.img)
        for c in miss: self.m[c] = ask(self.st, LEAFQ(c))
        if self.two and self.d is None: self.d = owl(self.img)
    def decisions(self, leaves):
        return {c: dec_of(p_full(c, self.m[c], self.d.get(c, 0.0)) if self.two else p_mllm(self.m[c])) for c in leaves}
    def scores(self, leaves):
        return {c: (p_full(c, self.m[c], self.d.get(c, 0.0)) if self.two else p_mllm(self.m[c])) for c in leaves}
def leaves_of(f, acc=None):
    acc = set() if acc is None else acc; k = next(iter(f))
    if k == "leaf": acc.add(f["leaf"])
    elif k == "not": leaves_of(f["not"], acc)
    elif k in ("and", "or"): [leaves_of(x, acc) for x in f[k]]
    return acc
def answer_requests(sess, C, tbox, qs, certify=True):
    need = set().union(*[leaves_of(concept_formula(C, q)) for q in qs]); sess.evidence(sorted(need))
    dec = sess.decisions(sorted(need)); sc = sess.scores(sorted(need)); out = []
    for q in qs:
        a = decide(C, q, dec)[0]
        if certify:
            cert = make_certificate(C, q, dec, scores=sc, band=(LO, HI)); assert verify(cert, tbox, LEAVES, dec, scores=sc, band=(LO, HI))
        out.append(a)
    return out
def tb(Uo): return {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}
ONTOS = {n: json.load(open(f"{O}/{f}")) for n, f in (("o1", "user_ontology.json"), ("o2", "user_ontology_o2.json"), ("wn", "user_ontology_wn.json"), ("oi", "user_ontology_oi.json"), ("lex", "user_ontology_lex.json"))}
COMPS = {n: Compiler(tb(u), LEAVES) for n, u in ONTOS.items()}; TBOX = {n: tb(u) for n, u in ONTOS.items()}
B1C = lambda U_, q: f'In this task, "{q}" means any of the following and nothing else: {", ".join(U_[q]["members"])}. Is there a "{q}" in the image? Answer yes or no.'
EDITS = [json.load(open(f"{O}/v2/edits/o1/v{k}.json")) for k in range(31)]
BV2 = json.load(open(f"{O}/v2/user_ontology_boolv2.json")); CB = Compiler(tb(BV2), LEAVES); BTEST = sorted(k for k, v in BV2.items() if v.get("scene") and v.get("split") == "test")
PREV = {c: float(np.mean([c in GOLD[i] for i in J["dev"]])) for c in LEAVES}
R = {k: [] for k in ["W1_onto_full", "W1_onto_mllm", "W1_b1c", "W1_cot", "W2_onto_full", "W2_onto_mllm", "W2_b1c", "W3_onto_full", "W3_onto_mllm", "W3_b1c",
                     "W4_onto_full", "W4_b1c", "W5_cold80_full", "W5_warm_query", "W6_partial_full", "W7_new_leaf", "W8_sat_eval_ms", "W8_sat_cert_ms", "W9_50certs",
                     "W10_prevalence", "W10_proof", "W10_prev_queries", "W10_proof_queries", "B2_compile_s_per_category"]}
rng = random.Random("v3cost")
for i in IMGS:
    qs = rng.sample(sorted(ONTOS["o1"]), 10); q1 = qs[:1]
    for two, tag in ((True, "full"), (False, "mllm")):
        dt, _ = timed(lambda: answer_requests(Session(i, two), COMPS["o1"], TBOX["o1"], q1)); R[f"W1_onto_{tag}"].append(dt)
        dt, _ = timed(lambda: answer_requests(Session(i, two), COMPS["o1"], TBOX["o1"], qs)); R[f"W2_onto_{tag}"].append(dt)
        def w3():
            s = Session(i, two)
            for n in ("o1", "o2", "wn", "oi", "lex"): answer_requests(s, COMPS[n], TBOX[n], rng.sample(sorted(ONTOS[n]), 10))
        dt, _ = timed(w3); R[f"W3_onto_{tag}"].append(dt)
    img = load_img(i)
    dt, _ = timed(lambda: b1c_question(load_img(i), B1C(ONTOS["o1"], q1[0]))); R["W1_b1c"].append(dt)
    dt, _ = timed(lambda: [b1c_question(img, B1C(ONTOS["o1"], q)) for q in qs]); R["W2_b1c"].append(dt + 0.0)
    dt, _ = timed(lambda: [b1c_question(img, B1C(ONTOS[n], q)) for n in ("o1", "o2", "wn", "oi", "lex") for q in rng.sample(sorted(ONTOS[n]), 10)]); R["W3_b1c"].append(dt)
    dt, _ = timed(lambda: cot(load_img(i), B1C(ONTOS["o1"], q1[0]).replace(" Answer yes or no.", " Think step by step, then finish with exactly 'Final answer: yes' or 'Final answer: no'."))); R["W1_cot"].append(dt)
    # W4: 30 versions x 10 questions, full pipeline, incremental compilation, cached evidence; B1-c re-asks each version
    def w4():
        s = Session(i, True); C = Compiler(tb(EDITS[0]), LEAVES); prev = tb(EDITS[0])
        for k in range(31):
            cur = tb(EDITS[k])
            if k:
                for name in sorted(set(prev) | set(cur)):
                    if prev.get(name) != cur.get(name): C.apply({"op": "delete", "concept": name} if name not in cur else {"op": "set", "concept": name, "definition": cur[name]})
            qq = [q for q in rng.sample(sorted(cur), min(10, len(cur))) if C.R[q].status != "rejected"]; answer_requests(s, C, cur, qq); prev = cur
    dt, _ = timed(w4); R["W4_onto_full"].append(dt)
    def w4b():
        for k in range(31):
            for q in rng.sample(sorted(EDITS[k]), min(10, len(EDITS[k]))): b1c_question(img, f'In this task, "{q}" means any of the following and nothing else: {", ".join(EDITS[k][q]["members"])}. Is there a "{q}" in the image? Answer yes or no.')
    dt, _ = timed(w4b); R["W4_b1c"].append(dt)
    # W5-W7 cache states
    s = Session(i, True); dt, _ = timed(lambda: s.evidence(LEAVES)); R["W5_cold80_full"].append(dt)
    dt, _ = timed(lambda: answer_requests(s, COMPS["o1"], TBOX["o1"], q1)); R["W5_warm_query"].append(dt)
    s2 = Session(i, True); need = sorted(set().union(*[leaves_of(concept_formula(COMPS["o1"], q)) for q in qs]))
    s2.m = {c: s.m[c] for c in need[::2]}; s2.d = s.d; dt, _ = timed(lambda: answer_requests(s2, COMPS["o1"], TBOX["o1"], qs)); R["W6_partial_full"].append(dt)
    s3 = Session(i, True); s3.m = {c: s.m[c] for c in LEAVES if c != "kite"}; s3.d = s.d; s3.img = img
    dt, _ = timed(lambda: s3.evidence(["kite"])); R["W7_new_leaf"].append(dt)
    # W8 large non-unate formula, most leaves undetermined
    big = {"and": [{"or": [{"leaf": LEAVES[j]}, {"not": {"leaf": LEAVES[j + 1]}}]} for j in range(0, 30, 2)] + [{"or": [{"leaf": LEAVES[0]}, {"not": {"leaf": LEAVES[0]}}]}]}
    dd = {c: (U if rng.random() < 0.8 else rng.choice((T, F))) for c in LEAVES}
    t0 = time.perf_counter(); eval3(big, dd, "exact"); R["W8_sat_eval_ms"].append(1000 * (time.perf_counter() - t0))
    Cbig = Compiler({"BIG": {"formula": {"and": [{"or": [{"has": LEAVES[j]}, {"not": {"has": LEAVES[j + 1]}}]} for j in range(0, 30, 2)]}}}, LEAVES)
    t0 = time.perf_counter(); cb = make_certificate(Cbig, "BIG", dd); assert verify(cb, {"BIG": Cbig.T["BIG"]}, LEAVES, dd); R["W8_sat_cert_ms"].append(1000 * (time.perf_counter() - t0))
    # W9 certificate heavy (evidence cached)
    dec = s.decisions(LEAVES); scs = s.scores(LEAVES)
    def w9():
        for n in ("o1", "o2", "wn", "oi", "lex"):
            for q in rng.sample(sorted(ONTOS[n]), 10):
                c_ = make_certificate(COMPS[n], q, dec, scores=scs, band=(LO, HI)); assert verify(c_, TBOX[n], LEAVES, dec, scores=scs, band=(LO, HI))
    dt, _ = timed(w9); R["W9_50certs"].append(dt)
    # W10 online acquisition, 10 Bool-V2 concepts, real GPU leaf queries (fresh session per strategy)
    bq = rng.sample(BTEST, 10)
    for strat in ("prevalence", "proof"):
        s4 = Session(i, True); s4.img = img; s4.d = s.d; nq = [0]
        def run():
            for q in bq:
                f = concept_formula(CB, q); L = sorted(leaves_of(f)); g = _miss_leaf(f)
                def state(): return {c: (dec_of(p_full(c, s4.m[c], s4.d.get(c, 0.0))) if c in s4.m else U) for c in L}
                while eval3(f, state(), "exact") == U and any(c not in s4.m for c in L):
                    if strat == "proof":
                        _, mt, mf = exact_value(g, state(), want_models=True); diff = [c for c in L if c not in s4.m and mt.get(c) != mf.get(c)]
                        nxt = max(diff, key=lambda c: PREV[c]) if diff else next(c for c in sorted(L, key=lambda c: -PREV[c]) if c not in s4.m)
                    else: nxt = next(c for c in sorted(L, key=lambda c: -PREV[c]) if c not in s4.m)
                    s4.evidence([nxt]); nq[0] += 1
        dt, _ = timed(run); R[f"W10_{strat}"].append(dt); R[f"W10_{'prev' if strat == 'prevalence' else 'proof'}_queries"].append(nq[0])
    print(i, {k: round(v[-1], 3) for k, v in R.items() if v}, flush=True)
peak7 = torch.cuda.max_memory_allocated() / 1e9
del v, M, omodel; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
# ---- B2-32B-CoT compilation cost (text-only 32B, 4-bit, 900 tokens), per category ----
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
sync(); t0 = time.time(); ctok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-32B-Instruct")
clm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-32B-Instruct", device_map={"": "cuda:0"}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval(); sync(); LOAD32 = time.time() - t0
src = open(os.path.join(os.environ["GROUND_ROOT"], "scripts/vnext/oc_llm_compile.py")).read()
for q in rng.sample(sorted(ONTOS["o1"]), 1 if os.environ.get("OC_SMOKE") else 10):
    rules = " ".join(f'A "{x}" is any of the following: {", ".join(ONTOS["o1"][x]["rules"][0]["of"])}.' for x in [q])
    prompt = (rules + f' Using only these definitions (they may differ from the usual meaning of the words), determine which objects from the vocabulary count as "{q}" in this task. '
              f"Vocabulary: {', '.join(LEAVES)}. Think step by step: expand every category that is defined in terms of other categories, apply every removal and addition, "
              "then check your list against each definition once more. Finish with one line of the form 'ANSWER: item1, item2, ...' using vocabulary items only.")
    ids = ctok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt").to(clm.device)
    sync(); t0 = time.perf_counter()
    with torch.inference_mode(): clm.generate(ids, max_new_tokens=900, do_sample=False)
    sync(); R["B2_compile_s_per_category"].append(time.perf_counter() - t0)
peak32 = torch.cuda.max_memory_allocated() / 1e9
summ = {k: {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "mean": float(np.mean(v)), "n": len(v)} for k, v in R.items() if v}
OUT = {"images": len(IMGS), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "caveat": "the card is shared with another user's job (not ours, not controlled); timings include that contention",
       "load_s": {"qwen2.5-vl-7b": LOAD7, "owlv2": LOADOWL, "qwen2.5-32b-instruct": LOAD32}, "peak_mem_gb": {"7b+owlv2": peak7, "32b": peak32}, "model_calls": CALLS,
       "band": [LO, HI], "summary_seconds": summ, "raw": R}
json.dump(OUT, open(f"{O}/v3/COST_V3" + ("_smoke" if os.environ.get("OC_SMOKE") else "") + ".json", "w"), indent=1); print(json.dumps(summ, indent=1))
