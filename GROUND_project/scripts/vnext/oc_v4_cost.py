"""GROUND-V4 cost (T7): equal caching, >= 100 images, p50/p95, with and without the detectors. One process, one GPU, both pipelines interleaved
per image on the same questions, GPU-synchronised wall clock; model loading and the one-off calibration fits are timed separately.
Images: 100 TEST images (seeded sample) + 3 warm-up images (not counted). Workloads per image:
  W1  one PartialMix-H question                          W2  the image's 6 PartialMix-H questions
  W3  W2 + the image's 8 Bool-V4 questions (two ontologies)
  W4  W2 under 10 renamed versions of the ontology (names change, definitions do not; T9 neutral renaming)
Pipelines:
  ground_full   one cached Qwen2.5-VL-7B prefix + one leaf query per distinct leaf/hyponym the workload mentions, OWLv2-large (COCO, 2x2
                tiles, hyponyms), Grounding-DINO on the mentioned leaves, calibrator, CRC leaf decisions, exact three-valued evaluation, credal
                bounds, and certificate generation + verification (witness = decided leaves; the verifier re-evaluates on the witness only)
  ground_nodet  as ground_full with MLLM evidence only (calibrator on the margin alone)
  b1_cached     the in-context B1 prompt (oc_v4_incontext_hf, three-way ending) with ONE cached image prefix per image and one suffix forward
                per question; identical (image, prompt) pairs are answered once (memo), so W4 re-asks only prompts whose text changed
Output: ontocontrol/v4/outputs/v4_cost.json (+ the same file in GROUND_V4/results/)."""
import copy, json, os, sys, time, zipfile, random, collections
from io import BytesIO
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.environ["GROUND_ROOT"])
import numpy as np, torch
from PIL import Image
import v4_prompts as VP
W = os.environ["VNEXT_W"]; OV = f"{W}/ontocontrol/v4"; D = os.environ["GROUND_DATA"]; SMOKE = bool(os.environ.get("OC_SMOKE"))
os.environ.setdefault("OC_V4_DIR", OV)
sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V4/evaluation")
T_IMPORT = time.time(); import v4_confirmatory as vc
from conformal.conformal import leaf_decision, venn_abers_table, answer_risk_bound
from credal.credal import credal_bounds, external_interval, CredalBudgetError
from ground_onto.compiler import Compiler
from ground_onto.decide import eval3, concept_formula
from ground_onto.semantics import T, F, U
J = json.load(open(f"{OV}/images.json")); COCO = vc.COCO; ALPHA = vc.ALPHA
NIMG = 4 if SMOKE else 100; WARM = 1 if SMOKE else 3
IMGS = random.Random("v4cost").sample(sorted(J["test"]), NIMG + WARM)
Z = {}
def load_img(i):
    zn = J["zip"][str(i)]
    if zn not in Z: Z[zn] = zipfile.ZipFile(f"{D}/coco/{zn}.zip")
    return Image.open(BytesIO(Z[zn].read(f"{zn}/{J['file'][str(i)]}"))).convert("RGB")
def sync(): torch.cuda.synchronize()
def timed(fn):
    sync(); t = time.perf_counter(); r = fn(); sync(); return time.perf_counter() - t, r
FIXED = {"import_and_load_stored_evidence_s": time.time() - T_IMPORT}
# ---------------- one-off calibration (fixed cost, stored CAL-FIT / CAL-CONF evidence) ----------------
t = time.time()
p_full = vc.fit_calibrator(vc.SOURCES_FULL); p_m7 = vc.fit_calibrator(("m7",))
CTX = {}
for name, p in (("full", p_full), ("nodet", p_m7)):
    s, y, g = [], [], []; cal = collections.defaultdict(lambda: ([], []))
    for i in vc.CALCONF:
        for c in COCO:
            v = p(i, c); s.append(v); y.append(vc.coco_y(i, c)); g.append(c); cal[c][0].append(v); cal[c][1].append(vc.coco_y(i, c))
    pooled = ([x for c in COCO for x in cal[c][0]], [y_ for c in COCO for y_ in cal[c][1]])
    CTX[name] = {"p": p, "thr": vc.mondrian_thresholds(s, y, g, ALPHA), "cal": {c: (cal[c] if sum(cal[c][1]) >= 20 else pooled) for c in COCO}}
vc.HYP_VA = vc.make_hyp_va(); RHO = {c: vc.rho_hat(c)[0] for c in vc.HYPO}
FIXED["calibration_fit_s"] = time.time() - t
# ---------------- questions and formulas ----------------
def onto(b): return vc.onto(b)
ON = {b: onto(b) for b in ("partialmix_h", "bool_v4")}
TBX = {b: vc.tb(ON[b]["ontology"]) for b in ON}; COMP = {b: Compiler(copy.deepcopy(TBX[b]), COCO) for b in ON}
t = time.time(); FORM = {b: {k: concept_formula(COMP[b], k) for k in ON[b]["ontology"]} for b in ON}; FIXED["compile_s"] = time.time() - t
QS = {b: collections.defaultdict(list) for b in ON}
for b in ON:
    for q in vc.qs(b, "test"): QS[b][q["image_id"]].append(q)
# ---------------- models ----------------
from qwen_vl_utils import process_vision_info
from ground.models.wrapper import VLM
from transformers import Owlv2Processor, Owlv2ForObjectDetection, AutoProcessor, AutoModelForZeroShotObjectDetection
torch.cuda.reset_peak_memory_stats()
t = time.time(); vv = VLM("qwen2_5_vl_7b", device="cuda:0"); proc, M = vv.processor, vv.model; sync(); FIXED["load_qwen7b_s"] = time.time() - t
t = time.time(); oproc = Owlv2Processor.from_pretrained("google/owlv2-large-patch14-ensemble"); omodel = Owlv2ForObjectDetection.from_pretrained("google/owlv2-large-patch14-ensemble").to("cuda:0").eval(); sync(); FIXED["load_owlv2_s"] = time.time() - t
t = time.time(); gid = os.environ.get("OC_GDINO", "IDEA-Research/grounding-dino-base"); gproc = AutoProcessor.from_pretrained(gid); gmodel = AutoModelForZeroShotObjectDetection.from_pretrained(gid).to("cuda:0").eval(); sync(); FIXED["load_gdino_s"] = time.time() - t
tok = proc.tokenizer
def first_ids(ws): return sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ws})
YS, NS, US = first_ids(("Yes", "yes", " Yes", " yes", "YES")), first_ids(("No", "no", " No", " no", "NO")), first_ids(("Unknown", "unknown", " Unknown", " unknown", "UNKNOWN"))
VEND = tok.convert_tokens_to_ids("<|vision_end|>")
@torch.inference_mode()
def prefill(img):   # identical to oc_v4_evidence / oc_v4_incontext_hf
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "x"}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ims, _ = process_vision_info(msgs)
    full = proc(text=[text], images=ims, return_tensors="pt").to(M.device); P = int((full["input_ids"][0] == VEND).nonzero()[-1]) + 1
    kw = {k: v for k, v in full.items() if k not in ("input_ids", "attention_mask")}
    out = M(input_ids=full["input_ids"][:, :P], attention_mask=full["attention_mask"][:, :P], use_cache=True, **kw); return (out.past_key_values, P, img)
@torch.inference_mode()
def suffix_logits(st, prompt):
    past, P, img = st
    t_ = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}], tokenize=False, add_generation_prompt=True)
    sfx = tok(t_.split("<|vision_end|>", 1)[1], add_special_tokens=False, return_tensors="pt")["input_ids"].to(M.device); S = sfx.shape[1]
    return M(input_ids=sfx, past_key_values=copy.deepcopy(past), attention_mask=torch.ones(1, P + S, dtype=torch.long, device=sfx.device),
             cache_position=torch.arange(P, P + S, device=sfx.device), use_cache=True).logits[0, -1].float()
def margin(st, prompt):
    lg = suffix_logits(st, prompt); return float(torch.logsumexp(lg[YS], 0) - torch.logsumexp(lg[NS], 0))
def a_(w): return ("an " if w[0] in "aeiou" else "a ") + w
LQ = lambda c: f"Is there {a_(c)} in the image? Answer yes or no."
TXT = {}
@torch.inference_mode()
def owl(img, names):   # identical arithmetic to oc_v4_evidence.owl (scores only)
    key = tuple(names)
    if key not in TXT:
        tt = oproc(text=[f"a photo of {a_(n)}" for n in names], return_tensors="pt", padding="max_length", truncation=True).to("cuda:0")
        e = omodel.owlv2.get_text_features(input_ids=tt["input_ids"], attention_mask=tt["attention_mask"]); TXT[key] = e / e.norm(dim=-1, keepdim=True)
    pv = oproc(images=img, return_tensors="pt")["pixel_values"].to("cuda:0")
    fm, _ = omodel.image_embedder(pixel_values=pv); b_, h_, w_, d_ = fm.shape
    logits, _ = omodel.class_predictor(fm.reshape(b_, h_ * w_, d_), TXT[key][None], None)
    return dict(zip(names, torch.sigmoid(logits[0]).float().max(0).values.cpu().tolist()))
@torch.inference_mode()
def gdino(img, names):   # identical to oc_v4_evidence.gdino (scores only)
    out = {}
    for s in range(0, len(names), 20):
        chunk = names[s:s + 20]; inp = gproc(images=img, text=". ".join(chunk) + ".", return_tensors="pt").to("cuda:0"); o = gmodel(**inp)
        res = gproc.post_process_grounded_object_detection(o, inp.input_ids, threshold=0.05, text_threshold=0.05, target_sizes=[img.size[::-1]])[0]
        labels = res.get("text_labels", res.get("labels")); per = collections.defaultdict(list)
        for sc, lab in zip(res["scores"].cpu().tolist(), labels):
            for n in chunk:
                if n in str(lab): per[n].append(float(sc))
        for n in chunk: out[n] = max(per[n]) if per[n] else 0.0
    return out
# ---------------- GROUND-V4 pipeline ----------------
def vars_of(forms):
    leaves, opens = set(), set()
    for f in forms:
        if f is None: continue
        for v in vc._vars(f): (opens if v.startswith("?") else leaves).add(v)
    return sorted(leaves), sorted(opens)
def open_concept(v): return v[1:].replace("other kinds of ", "").replace(" not listed", "")
from ground_onto.certificate import make_certificate, verify as cert_verify
def thr_pair(t): lo, hi = t; return [-1.0 if lo is None else lo, 2.0 if hi is None else hi]
def decide(b, k, f, i, ctxn, hy_iv):
    """GROUND-V4 answer at the fixed operating point (1 - alpha, alpha); returns (answer, cert_gen_s, cert_verify_s). Certified answers carry
    the V3 certificate object (minimised witness, per-leaf CRC thresholds) checked by the independent Z3 verifier, as in T5."""
    if f is None: return "REJECTED", 0.0, 0.0
    ctx = CTX[ctxn]; dec = {}; sc = {}
    for v in vc._vars(f):
        if not v.startswith("?"): sc[v] = ctx["p"](i, v); dec[v] = {"T": T, "F": F, "U": U}[leaf_decision(sc[v], ctx["thr"][v])]
    val = eval3(f, dec, "exact")
    if val != U:
        t0 = time.perf_counter(); cert = make_certificate(COMP[b], k, dec, scores=sc)
        for r in cert.get("witness", []) + cert.get("known", []): r["threshold"] = thr_pair(ctx["thr"][r["leaf"]])
        tg = time.perf_counter() - t0
        t0 = time.perf_counter(); ok = cert_verify(cert, TBX[b], COCO, dec, scores=sc); tv = time.perf_counter() - t0
        assert ok, "certificate failed to verify"
        return {T: "YES", F: "NO"}[val], tg, tv
    iv = {}
    for v in vc._vars(f):
        if v.startswith("?"):
            c = open_concept(v); iv[v] = external_interval([hy_iv(h) for h in vc.HYPO.get(c, [])], RHO.get(c, 1.0))
        else: iv[v] = venn_abers_table(*ctx["cal"][v], [ctx["p"](i, v)])[0]
    try: lo, hi = credal_bounds(f, iv)
    except CredalBudgetError: return "ERROR", 0.0, 0.0
    return ("YES" if lo > 1 - ALPHA else "NO" if hi <= ALPHA else "UNKNOWN"), 0.0, 0.0
def ground(i, img, forms, detectors, stats):
    """fresh evidence for exactly the leaves/hyponyms the formulas mention, written into the analysis' evidence tables (vc.E), then decided."""
    leaves, opens = vars_of([f for _, f in forms]); hyps = sorted({h for v in opens for h in vc.HYPO.get(open_concept(v), [])})
    t0 = time.perf_counter(); st = prefill(img); sync(); stats["prefill"] += time.perf_counter() - t0
    t0 = time.perf_counter(); m = {c: margin(st, LQ(c)) for c in leaves}; mh = {h: margin(st, LQ(h)) for h in hyps}; sync(); stats["leaf_queries"] += time.perf_counter() - t0
    stats["n_leaf_queries"] += len(leaves) + len(hyps)
    E = vc.E; E["m7_coco"][i] = {"image_id": i, "m": m}
    if detectors:
        t0 = time.perf_counter()
        s = owl(img, COCO); Wd, Ht = img.size; best = collections.defaultdict(float)
        for x0, y0 in ((0, 0), (Wd // 2, 0), (0, Ht // 2), (Wd // 2, Ht // 2)):
            for c, v in owl(img.crop((x0, y0, x0 + Wd // 2, y0 + Ht // 2)), COCO).items(): best[c] = max(best[c], v)
        sh = owl(img, hyps) if hyps else {}; g = gdino(img, leaves) if leaves else {}; sync(); stats["detectors"] += time.perf_counter() - t0
        E["owl_coco"][i] = {"image_id": i, "s": s}; E["owl_tiles"][i] = {"image_id": i, "s": dict(best)}; E["gdino_coco"][i] = {"image_id": i, "s": g}
    else: sh = {}
    hy_iv = lambda h: (0.0, 1.0) if h not in mh else vc.HYP_VA(mh[h], sh.get(h, 0.0))
    t0 = time.perf_counter(); out = []; cg = cv = 0.0
    for (b, k), f in forms:
        a, g_, v_ = decide(b, k, f, i, "full" if detectors else "nodet", hy_iv); out.append(a); cg += g_; cv += v_
    stats["reasoning"] += time.perf_counter() - t0 - cg - cv; stats["cert_gen"] += cg; stats["cert_verify"] += cv
    return out
# ---------------- in-context B1, cached ----------------
def b1_prompt(b, q, name):
    o, names = ON[b]["ontology"], ON[b].get("names", {})
    _, defs = VP.definitions(o, {**names, q["category"]: [name]}, q["category"])
    return VP.SEMANTICS + "\n" + VP.EXAMPLES + "\n" + "Definitions: " + " ".join(defs) + "\n" + VP.question(o, q["category"], name) + (VP.SCORED_2 if b == "bool_v4" else VP.SCORED_3)
def b1(img, prompts, stats):
    t0 = time.perf_counter(); st = prefill(img); sync(); stats["prefill"] += time.perf_counter() - t0
    memo = {}; t0 = time.perf_counter()
    for p in prompts:
        if p in memo: continue
        lg = suffix_logits(st, p); memo[p] = int(torch.argmax(torch.stack([torch.logsumexp(lg[ids], 0) for ids in (YS, NS, US)])))
    sync(); stats["questions"] += time.perf_counter() - t0; stats["n_forwards"] += len(memo)
# ---------------- workloads ----------------
RENAMES = 10
def workload(i, w):
    """[(bench, question, display name)] for workload w."""
    h = sorted(QS["partialmix_h"][i], key=lambda q: q["category"]); bq = sorted(QS["bool_v4"][i], key=lambda q: q["category"])
    nm = lambda b, q: q.get("name") or q["category"]
    if w == "W1": return [("partialmix_h", q, nm("partialmix_h", q)) for q in h[:1]]
    if w == "W2": return [("partialmix_h", q, nm("partialmix_h", q)) for q in h]
    if w == "W3": return [("partialmix_h", q, nm("partialmix_h", q)) for q in h] + [("bool_v4", q, nm("bool_v4", q)) for q in bq]
    return [("partialmix_h", q, f"concept {chr(65 + k)}{j}") for k in range(RENAMES) for j, q in enumerate(h)]
WL = ("W1", "W2", "W3", "W4"); PIPES = ("ground_full", "ground_nodet", "b1_cached")
R = {p: {w: [] for w in WL} for p in PIPES}; BREAK = {p: {w: collections.Counter() for w in WL} for p in PIPES}
t_all = time.time()
for k, i in enumerate(IMGS):
    img0 = load_img(i)
    for w in WL:
        wl = workload(i, w)
        for p in PIPES:
            stats = collections.Counter()
            if p == "b1_cached": dt, _ = timed(lambda: b1(load_img(i), [b1_prompt(b, q, n) for b, q, n in wl], stats))
            else: dt, _ = timed(lambda: ground(i, load_img(i), [((b, q["category"]), FORM[b][q["category"]]) for b, q, _ in wl], p == "ground_full", stats))
            if k >= WARM: R[p][w].append(dt); BREAK[p][w].update(stats)
    if k >= WARM: print(k - WARM + 1, i, {p: {w: round(R[p][w][-1], 3) for w in WL} for p in PIPES}, flush=True)
def summ(v): return {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)), "mean": float(np.mean(v)), "n": len(v)}
OUT = {"images": NIMG, "warmup_images": WARM, "image_ids": IMGS[WARM:], "gpu": torch.cuda.get_device_name(0), "renamed_versions": RENAMES,
       "operating_point": [1 - ALPHA, ALPHA], "fixed_costs_s": FIXED, "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
       "summary_seconds": {p: {w: summ(R[p][w]) for w in WL} for p in PIPES},
       "breakdown_mean_s": {p: {w: {k_: v / NIMG for k_, v in BREAK[p][w].items()} for w in WL} for p in PIPES},
       "note": "shared machine; both pipelines in the same process, interleaved per image; model loading and calibration fits excluded from per-image times",
       "raw": R, "wall_s": time.time() - t_all}
for path in (f"{OV}/outputs/v4_cost{'_smoke' if SMOKE else ''}.json", f"/home/tahirahmad/GROUND_project/GROUND_V4/results/v4_cost{'_smoke' if SMOKE else ''}.json"):
    json.dump(OUT, open(path, "w"), indent=1)
print(json.dumps({k: OUT[k] for k in ("summary_seconds", "fixed_costs_s", "peak_gpu_mem_gb")}, indent=1))
