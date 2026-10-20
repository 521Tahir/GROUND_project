"""GROUND V5 cost, equal caching, same process, interleaved per image, GPU-synchronised wall clock (exclusive card). 20 DEV images of OC_COST_SET
(v5 after the lock; v3 for the smoke test), the o1/o2/WordNet/Open-Images/o1-misleading ontologies and the o1 31-version edit stream, as in V3.

Pipelines timed per request (image read + prefill + leaf evidence + calibration + decision + certificate generation/verification):
  onto_batched_full    GROUND-ONTO V5, two-source evidence: ONE batched suffix forward for all leaves the request needs (prefix expanded along
                       the batch axis), OWLv2-large (+ 2x2 tiles) and Grounding-DINO once per image (cached across requests, ontologies and versions),
                       calibrator A5 (DEV-fitted weights from v5_evidence.py), product aggregation with the configured operating point
  onto_batched_mllm    same with MLLM evidence only (calibrator MLLM-only sigmoid(margin); no detector pass)
  onto_seq_full        V3-style: one suffix forward per leaf with a deep-copied KV cache (reference)
  onto_acq_full        W1 only: detector-conditioned information-gain acquisition (sequential leaf queries, stop when exact value is determinate)
  b1c_cached           in-context B1-c, one cached prefill per image, one suffix forward per question, memoisation of repeated prompts (V3 fair baseline)
Workloads: W1 one question; W2 ten questions; W3 five ontologies x ten; W4 31 versions x ten (incremental recompilation; unchanged definitions
memoised for B1-c). Output: ontocontrol/v5/COST_V5.json (median, p95, mean per workload; fixed costs; peak memory)."""
import copy, json, os, sys, time, zipfile, random, collections
from io import BytesIO
sys.path.insert(0, os.environ["GROUND_ROOT"]); sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V3/code"); sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V5/code"); sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V4")
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np, torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers.cache_utils import DynamicCache
from ground_onto.compiler import Compiler
from ground_onto.decide import concept_formula, eval3
from ground_onto.certificate import make_certificate, verify
from ground_onto.semantics import T, F, U
from ground_v5.decide import Agg, bounds, three_state, leaves_of, next_leaf
W = os.environ["VNEXT_W"]; O = f"{W}/ontocontrol"; D = os.environ["GROUND_DATA"]; SET = os.environ.get("OC_COST_SET", "v5"); SMOKE = bool(os.environ.get("OC_SMOKE"))
J = json.load(open(f"{O}/{SET}/images.json")); IMGS = J["dev"][:2] if SMOKE else J["dev"][:20]; zf = zipfile.ZipFile(f"{D}/coco/val2014.zip")
COCO = sorted(c["name"] for c in json.loads(zipfile.ZipFile(f"{D}/coco/annotations_trainval2014.zip").read("annotations/instances_val2014.json"))["categories"]); LEAVES = COCO
def load_img(i): return Image.open(BytesIO(zf.read(f"val2014/{J['file'][str(i)]}"))).convert("RGB")
def a_(w): return ("an " if w[0] in "aeiou" else "a ") + w
def sync(): torch.cuda.synchronize()
def timed(fn):
    sync(); t = time.perf_counter(); r = fn(); sync(); return time.perf_counter() - t, r
# ---- calibrator (DEV-fitted weights of this set) and operating point ----
CALV = json.load(open(f"{O}/v5/calib/{SET}_A5_calibrator.json")); POOL = np.array(CALV["pooled"]); OFF = {c: np.array(o) for c, o in CALV["offsets"].items()}
SEL = json.loads(os.environ["OC_V5_SEL"]) if os.environ.get("OC_V5_SEL") else None   # {"op": <MLLM-only member op>, "delta": float}
OP = json.loads(os.environ.get("OC_V5_OP", '{"agg": {"kind": "product", "L": 1.0}, "a": 0.2, "b": 0.02, "band": [0.377, 0.5]}'))
AGG = Agg(OP["agg"]["kind"], OP["agg"].get("L", 1.0))
def sig(z): return 1 / (1 + np.exp(-z))
def p_full(c, m, owl_s, tile_s, gd_s):
    z = float(np.array([m, owl_s, tile_s, gd_s, 1.0]) @ POOL)
    if c in OFF: z = float(np.array([z, 1.0]) @ OFF[c])
    return sig(z)
def p_mllm(m): return sig(m)
# ---- models ----
from ground.models.wrapper import VLM
sync(); t0 = time.time(); v = VLM("qwen2_5_vl_7b", device="cuda:0"); proc, M = v.processor, v.model; sync(); LOAD7 = time.time() - t0; tok = proc.tokenizer
YS = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("Yes", "yes", " Yes", " yes", "YES")}); NS = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ("No", "no", " No", " no", "NO")})
VEND = tok.convert_tokens_to_ids("<|vision_end|>"); PAD = tok.pad_token_id if tok.pad_token_id is not None else 0
from transformers import Owlv2Processor, Owlv2ForObjectDetection, AutoProcessor, AutoModelForZeroShotObjectDetection
from torchvision.ops import nms
sync(); t0 = time.time()
src = open(f"{HERE}/oc_v4_evidence.py").read(); det = src[src.index("    oproc = Owlv2Processor"):src.index("    names_lvis = ")]
exec("\n".join(l[4:] for l in det.splitlines())); sync(); LOADDET = time.time() - t0      # owl(img, names, boxes), gdino(img, names)
@torch.inference_mode()
def prefill(img):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "x"}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
    full = proc(text=[text], images=ims, return_tensors="pt").to(M.device); P = int((full["input_ids"][0] == VEND).nonzero()[-1]) + 1
    out = M(input_ids=full["input_ids"][:, :P], attention_mask=full["attention_mask"][:, :P], pixel_values=full["pixel_values"], image_grid_thw=full["image_grid_thw"], use_cache=True)
    return (out.past_key_values, P, img)
def suffix_ids(img, prompt):
    t_ = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}], tokenize=False, add_generation_prompt=True)
    return tok(t_.split("<|vision_end|>", 1)[1], add_special_tokens=False)["input_ids"]
@torch.inference_mode()
def ask_seq(st, prompt):
    past, P, img = st; sfx = torch.tensor([suffix_ids(img, prompt)], device=M.device); S = sfx.shape[1]
    lg = M(input_ids=sfx, past_key_values=copy.deepcopy(past), attention_mask=torch.ones(1, P + S, dtype=torch.long, device=sfx.device), cache_position=torch.arange(P, P + S, device=sfx.device), use_cache=True).logits[0, -1].float()
    return float(torch.logsumexp(lg[YS], 0) - torch.logsumexp(lg[NS], 0))
def expand_cache(past, B):
    new = DynamicCache()
    for layer in range(len(past)):
        k, v_ = past[layer]; new.update(k.expand(B, *k.shape[1:]).contiguous(), v_.expand(B, *v_.shape[1:]).contiguous(), layer)
    return new
@torch.inference_mode()
def ask_batch(st, prompts, chunk=int(os.environ.get("OC_CHUNK", "40"))):
    past, P, img = st; out = []
    for s in range(0, len(prompts), chunk):
        ids = [suffix_ids(img, p_) for p_ in prompts[s:s + chunk]]; B = len(ids); S = max(map(len, ids))
        x = torch.full((B, S), PAD, dtype=torch.long, device=M.device); am = torch.zeros(B, P + S, dtype=torch.long, device=M.device); am[:, :P] = 1; last = []
        for r, seq in enumerate(ids): x[r, :len(seq)] = torch.tensor(seq, device=M.device); am[r, P:P + len(seq)] = 1; last.append(len(seq) - 1)
        rd = M.model.rope_deltas if hasattr(M.model, 'rope_deltas') and M.model.rope_deltas is not None else torch.zeros(1, 1, device=M.device)
        pos = (torch.arange(P, P + S, device=M.device) + rd.reshape(-1)[0]).view(1, 1, S).expand(3, B, S)   # explicit mRoPE positions: text continuation of the cached prefix for every row
        lg = M(input_ids=x, past_key_values=expand_cache(past, B), attention_mask=am, position_ids=pos, cache_position=torch.arange(P, P + S, device=M.device), use_cache=True).logits.float()
        for r, l in enumerate(last): out.append(float(torch.logsumexp(lg[r, l, YS], 0) - torch.logsumexp(lg[r, l, NS], 0)))
    return out
LQ = lambda c: f"Is there {a_(c)} in the image? Answer yes or no."
@torch.inference_mode()
def detectors(img):
    s, _ = owl(img, COCO); Wd, Ht = img.size; best = collections.defaultdict(float)
    for x0, y0 in ((0, 0), (Wd // 2, 0), (0, Ht // 2), (Wd // 2, Ht // 2)):
        s_, _ = owl(img.crop((x0, y0, x0 + Wd // 2, y0 + Ht // 2)), COCO)
        for c, v_ in s_.items(): best[c] = max(best[c], v_)
    g, _ = gdino(img, COCO); return s, dict(best), g
# ---- ontologies, edit stream ----
def tb(Uo): return {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in Uo.items()}
ONTOS = {n: json.load(open(f"{O}/{f}")) for n, f in (("o1", "user_ontology.json"), ("o2", "user_ontology_o2.json"), ("wn", "user_ontology_wn.json"), ("oi", "user_ontology_oi.json"), ("lex", "user_ontology_lex.json"))}
COMPS = {n: Compiler(tb(u), LEAVES) for n, u in ONTOS.items()}; TBOX = {n: tb(u) for n, u in ONTOS.items()}
B1C = lambda U_, q: f'In this task, "{q}" means any of the following and nothing else: {", ".join(U_[q]["members"])}. Is there a "{q}" in the image? Answer yes or no.'
EDITS = [json.load(open(f"{O}/v2/edits/o1/v{k}.json")) for k in range(31)]
# ---- GROUND-ONTO V5 session: per-image evidence cache ----
class Session:
    def __init__(self, img_id, two_source, batched):
        self.i = img_id; self.two = two_source; self.batched = batched; self.m = {}; self.det = None; self.st = None; self.img = None
    def evidence(self, leaves):
        if self.img is None: self.img = load_img(self.i)
        miss = [c for c in leaves if c not in self.m]
        if miss:
            if self.st is None: self.st = prefill(self.img)
            if self.batched:
                for c, m in zip(miss, ask_batch(self.st, [LQ(c) for c in miss])): self.m[c] = m
            else:
                for c in miss: self.m[c] = ask_seq(self.st, LQ(c))
        if self.two and self.det is None: self.det = detectors(self.img)
    def probs(self, leaves):
        if self.two: s, t, g = self.det; return {c: p_full(c, self.m[c], s.get(c, 0.0), t.get(c, 0.0), g.get(c, 0.0)) for c in leaves}
        return {c: p_mllm(self.m[c]) for c in leaves}
def answer_requests(sess, C, tbox, qs, certify=True):
    forms = {q: concept_formula(C, q) for q in qs}; need = sorted(set().union(*[set(leaves_of(f)) for f in forms.values()]))
    sess.evidence(need); pr = sess.probs(need); out = []
    lo, hi = OP["band"]
    for q, f in forms.items():
        dec = {c: (T if pr[c] > hi else F if pr[c] <= lo else U) for c in leaves_of(f)}; vb = eval3(f, dec, "exact")
        if vb != U:
            a = {T: "YES", F: "NO"}[vb]
            if certify:
                cert = make_certificate(C, q, dec, scores={c: pr[c] for c in leaves_of(f)}, band=(lo, hi)); assert verify(cert, tbox, LEAVES, dec, scores={c: pr[c] for c in leaves_of(f)}, band=(lo, hi))
        else:
            lo_, hi_ = bounds(f, {c: pr[c] for c in leaves_of(f)}, AGG); a = three_state(lo_, hi_, OP["a"], OP["b"])
        out.append(a)
    return out
def member_answer(op, f, pr, mode="three"):
    """answer of a family member (band / crisp / aggregation / hybrid) from leaf probabilities pr; returns (answer, margin to the decision boundary)."""
    if "band" in op or "tau" in op:
        lo, hi = (op["tau"], op["tau"]) if "tau" in op else op["band"]
        dec = {c: (T if pr[c] > hi else F if pr[c] <= lo else U) for c in leaves_of(f)}; v_ = eval3(f, dec, "exact")
        if v_ != U or "agg" not in op: return {T: "YES", F: "NO", U: "UNKNOWN"}[v_], float("inf")
    agg = Agg(op["agg"]["kind"], op["agg"].get("L", 1.0)); lo_, hi_ = bounds(f, pr, agg)
    if "t" in op and "a" not in op: return ("YES" if (lo_ + hi_) / 2 > op["t"] else "NO"), abs((lo_ + hi_) / 2 - op["t"])
    a, b = op["a"], op["b"]; ans = three_state(lo_, hi_, a, b)
    return ans, (lo_ - a if ans == "YES" else (b - hi_ if ans == "NO" else (min(a - lo_, hi_ - b) if hi_ > b else a - lo_)))
def answer_selective(sess, C, qs):
    """MLLM-only member answers; the detector pass runs only if some question of the request is within SEL['delta'] of its boundary."""
    forms = {q: concept_formula(C, q) for q in qs}; need = sorted(set().union(*[set(leaves_of(f)) for f in forms.values()]))
    sess.two = False; sess.evidence(need); prm = sess.probs(need); out = {}; close = []
    for q, f in forms.items():
        a, m = member_answer(SEL["op"], f, {c: prm[c] for c in leaves_of(f)}); out[q] = a
        if m < SEL["delta"]: close.append(q)
    if close:
        sess.two = True; sess.evidence(need); pra = sess.probs(need)
        for q in close: out[q], _ = member_answer(OP, forms[q], {c: pra[c] for c in leaves_of(forms[q])})
    sess.two = True; return [out[q] for q in qs], len(close)
# detector-conditioned acquisition for one question (W1): prior from the detector pass, sequential MLLM queries, exact early stopping
DPRIOR = json.load(open(f"{O}/v5/calib/{SET}_detprior.json")) if os.path.exists(f"{O}/v5/calib/{SET}_detprior.json") else None
def answer_acquire(sess, C, q):
    f = concept_formula(C, q); L = leaves_of(f)
    if sess.img is None: sess.img = load_img(sess.i)
    if sess.det is None: sess.det = detectors(sess.img)
    s, t, g = sess.det
    prior = {c: (0.5 if DPRIOR is None else DPRIOR["P_T"][min(int(np.searchsorted(DPRIOR["edges"], s.get(c, 0.0), side="right")), len(DPRIOR["P_T"]) - 1)]) for c in L}
    acq = {}; lo, hi = OP["band"]
    while True:
        dec = {c: acq.get(c, U) for c in L}; v_ = eval3(f, dec, "exact")
        if v_ != U or len(acq) == len(L): break
        c = next_leaf(f, acq, prior)
        if sess.st is None: sess.st = prefill(sess.img)
        m = ask_seq(sess.st, LQ(c)); sess.m[c] = m; pc = p_full(c, m, s.get(c, 0.0), t.get(c, 0.0), g.get(c, 0.0)); acq[c] = T if pc > hi else F if pc <= lo else U
    return {T: "YES", F: "NO", U: "UNKNOWN"}[v_], len(acq)
# ---- run ----
R = collections.defaultdict(list); NAMES = ("o1", "o2", "wn", "oi", "lex")
for i in IMGS:
    sampler = lambda tag: random.Random(f"v5cost|{i}|{tag}")
    qs = sampler("w1").sample(sorted(ONTOS["o1"]), 10); q1 = qs[:1]
    for tag, two, batched in (("batched_full", True, True), ("batched_mllm", False, True), ("seq_full", True, False)):
        dt, _ = timed(lambda: answer_requests(Session(i, two, batched), COMPS["o1"], TBOX["o1"], q1)); R[f"W1_onto_{tag}"].append(dt)
        dt, _ = timed(lambda: answer_requests(Session(i, two, batched), COMPS["o1"], TBOX["o1"], qs)); R[f"W2_onto_{tag}"].append(dt)
        def w3():
            s_ = Session(i, two, batched); r = sampler("w3")
            for n in NAMES: answer_requests(s_, COMPS[n], TBOX[n], r.sample(sorted(ONTOS[n]), 10))
        dt, _ = timed(w3); R[f"W3_onto_{tag}"].append(dt)
        if tag == "seq_full" and not SMOKE and i != IMGS[0]: continue        # the sequential reference is timed on W1-W3 only (W4 once)
        def w4():
            s_ = Session(i, two, batched); C = Compiler(tb(EDITS[0]), LEAVES); prev = tb(EDITS[0]); r = sampler("w4")
            for k in range(31):
                cur = tb(EDITS[k])
                if k:
                    for name in sorted(set(prev) | set(cur)):
                        if prev.get(name) != cur.get(name): C.apply({"op": "delete", "concept": name} if name not in cur else {"op": "set", "concept": name, "definition": cur[name]})
                qq = [q for q in r.sample(sorted(cur), min(10, len(cur))) if C.R[q].status != "rejected"]; answer_requests(s_, C, cur, qq); prev = cur
        dt, _ = timed(w4); R[f"W4_onto_{tag}"].append(dt)
    dt, (ans, nq) = timed(lambda: answer_acquire(Session(i, True, False), COMPS["o1"], q1[0])); R["W1_onto_acq_full"].append(dt); R["W1_acq_queries"].append(nq)
    if SEL:
        dt, (_, nc) = timed(lambda: answer_selective(Session(i, False, True), COMPS["o1"], q1)); R["W1_onto_selective"].append(dt); R["W1_selective_detector"].append(float(nc > 0))
        dt, (_, nc) = timed(lambda: answer_selective(Session(i, False, True), COMPS["o1"], qs)); R["W2_onto_selective"].append(dt); R["W2_selective_detector"].append(float(nc > 0))
        def w3s():
            s_ = Session(i, False, True); r = sampler("w3"); n_ = 0
            for n in NAMES: _, c_ = answer_selective(s_, COMPS[n], r.sample(sorted(ONTOS[n]), 10)); n_ += c_
            return n_
        dt, nc = timed(w3s); R["W3_onto_selective"].append(dt); R["W3_selective_detector"].append(float(nc > 0))
    # B1-c with a cached prefill (and memoisation of repeated prompts), as in the V3 fair comparison
    def b1c_cached(prompts, memo=None):
        st = prefill(load_img(i)); n = 0
        for p_ in prompts:
            if memo is not None and p_ in memo: continue
            val = ask_seq(st, p_); n += 1
            if memo is not None: memo[p_] = val
        return n
    dt, _ = timed(lambda: b1c_cached([B1C(ONTOS["o1"], q1[0])])); R["W1_b1c_cached"].append(dt)
    dt, _ = timed(lambda: b1c_cached([B1C(ONTOS["o1"], q) for q in qs])); R["W2_b1c_cached"].append(dt)
    def w3b(): r = sampler("w3"); return b1c_cached([B1C(ONTOS[n], q) for n in NAMES for q in r.sample(sorted(ONTOS[n]), 10)], memo={})
    dt, _ = timed(w3b); R["W3_b1c_cached"].append(dt)
    def w4b():
        r = sampler("w4"); prompts = []
        for k in range(31):
            cur = EDITS[k]
            for q in r.sample(sorted(cur), min(10, len(cur))): prompts.append(B1C(cur, q))
        return b1c_cached(prompts, memo={})
    dt, n_ = timed(w4b); R["W4_b1c_cached_memo"].append(dt); R["W4_b1c_asks"].append(n_)
    # fixed costs once per image: prefill, detector pass, all-80 batched
    dt, st = timed(lambda: prefill(load_img(i))); R["prefill"].append(dt)
    dt, _ = timed(lambda: detectors(st[2])); R["detectors_pass"].append(dt)
    dt, _ = timed(lambda: ask_batch(st, [LQ(c) for c in COCO])); R["all80_batched"].append(dt)
    print(i, {k: round(v_[-1], 3) for k, v_ in R.items() if v_}, flush=True)
summ = {k: {"median": float(np.median(v_)), "p95": float(np.percentile(v_, 95)), "mean": float(np.mean(v_)), "n": len(v_)} for k, v_ in R.items() if v_}
OUT = {"set": SET, "images": len(IMGS), "operating_point": OP, "calibrator": "A5 (DEV-fitted)", "model_load_s": {"qwen7b": LOAD7, "detectors": LOADDET}, "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
       "gpu": torch.cuda.get_device_name(0), "note": "exclusive card; both pipelines in the same process, interleaved per image; model loading excluded from per-request times", "summary_seconds": summ, "raw": dict(R)}
json.dump(OUT, open(f"{O}/v5/COST_V5{'_smoke' if SMOKE else ''}{'' if SET == 'v5' else '_' + SET}.json", "w"), indent=1); print(json.dumps(summ, indent=1))
