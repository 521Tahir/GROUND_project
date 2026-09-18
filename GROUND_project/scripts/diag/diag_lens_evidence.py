"""DIAG (not a table row): is the LEXICAL-ANCHOR LOGIT LENS on the visual
tokens a usable object-evidence signal?

For N POPE questions ("Is there a <obj>?"), prefill once, capture the decoder
hidden states at several layers, apply the final norm (logit lens) and score
the queried concept C by
  raw_max  = max_v <norm(h_v), W_anchor[C]>                  (mean name-token logit)
  z_max    = max_v z_v[C],  z_v = standardize over concepts of <norm(h_v), W_anchor>
  z_mean   = mean_v z_v[C]
  z_top8   = mean of the 8 largest z_v[C] over visual tokens
and report AUC vs gold yes/no per layer and per POPE split. The geometry
signal (diag_ovv_signal) scored 0.58; this needs >~0.75 to drive a brake.
"""
import os, sys, time, torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.ground_vlm import GroundEval
from ground.eval.datasets import load_benchmark
from ground.eval.extractor import PhraseMatcher, _norm_words

CK = sys.argv[1]; N = int(os.environ.get("DIAG_N", "200"))
LAYERS = [int(x) for x in os.environ.get("DIAG_LAYERS", "8,12,16,20,24,27").split(",")]
t0 = time.time()
model = GroundEval(os.environ["GROUND_CKPT"] + "/" + CK, device="cuda:0"); gm = model.gm
tb = gm.tbox; names = tb.concepts; matcher = PhraseMatcher(names)
layers = gm._decoder_layers()
# final norm: sibling of the layers container
m = gm.backbone
norm = None
for path in ("model.language_model.norm", "model.norm", "language_model.model.norm"):
    obj = m
    try:
        for part in path.split("."):
            obj = getattr(obj, part)
        norm = obj; break
    except AttributeError:
        continue
assert norm is not None, "final norm not found"
anchor = gm.omp.router.anchor                                   # [N,H] fp32
print(f"[load] {time.time()-t0:.0f}s ckpt={CK} layers={LAYERS} anchor={tuple(anchor.shape)}", flush=True)

cap = {}
hooks = [layers[L].register_forward_hook(
    (lambda L: lambda mod, i, o: cap.__setitem__(L, (o[0] if isinstance(o, tuple) else o)))(L))
    for L in LAYERS]

def evidence(image, prompt, C):
    msgs = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    text = model.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    from qwen_vl_utils import process_vision_info
    imgs, _ = process_vision_info(msgs)
    inputs = model.processor(text=[text], images=imgs, padding=True, return_tensors="pt").to(model.device)
    gm.clear_context(); cap.clear()
    with torch.no_grad():
        gm(**inputs)
        vm = gm._ctx["vis_mask"][0]
        out = {}
        for L in LAYERS:
            hv = norm(cap[L][0][vm]).float()                   # [Tv,H]
            lg = hv @ anchor.T                                  # [Tv,N]
            z = (lg - lg.mean(-1, keepdim=True)) / (lg.std(-1, keepdim=True) + 1e-6)
            zc = z[:, C]
            out[L] = (float(lg[:, C].max()), float(zc.max()), float(zc.mean()),
                      float(zc.topk(min(8, zc.numel())).values.mean()))
    return out

def auc(pairs):
    pos = [s for s, g in pairs if g]; neg = [s for s, g in pairs if not g]
    if not pos or not neg: return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))

recs = load_benchmark("pope", n=N, seed=0)
res = {}; skipped = 0
for k, r in enumerate(recs):
    words = _norm_words(r["question"])
    hits = [cid for _, _, cid in matcher.find(words)]
    hits = [c for c in hits if names[c] not in ("image", "picture", "photo", "there")]
    if not hits: skipped += 1; continue
    C = hits[-1]
    ev = evidence(r["image"], r["prompt"], C)
    for L, v in ev.items():
        res.setdefault((r["split_tag"], L), []).append((*v, r["gold"]))
    if k % 50 == 0: print(f"  {k}/{len(recs)} {time.time()-t0:.0f}s", flush=True)
print(f"[data] scored={len(recs)-skipped} skipped(no concept)={skipped}", flush=True)
splits = sorted({s for s, _ in res})
for L in LAYERS:
    for split in splits + ["ALL"]:
        rows = [x for (s, l), v in res.items() if l == L and (split == "ALL" or s == split) for x in v]
        if not rows: continue
        print(f"[L{L:02d} {split:12s}] n={len(rows)} AUC raw_max={auc([(x[0],x[4]) for x in rows]):.3f} "
              f"z_max={auc([(x[1],x[4]) for x in rows]):.3f} z_mean={auc([(x[2],x[4]) for x in rows]):.3f} "
              f"z_top8={auc([(x[3],x[4]) for x in rows]):.3f}", flush=True)
for h in hooks: h.remove()
print(f"[done] {time.time()-t0:.0f}s", flush=True)
