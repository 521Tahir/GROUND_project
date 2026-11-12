"""E6 — router abstention / calibration at mention vs NON-mention positions (DEV images; teacher-forced on the model's own
caption). For every text position q (causal decoder: the state at q-1 emits token q) we record route_p (p_t) and whether
token q starts/continues a lexicon mention. Reports: mean p_t at mention vs non-mention positions, fraction routed (p>0.5),
abstention precision/recall (abstain = p<=0.5; positive class = non-mention), ECE of p_t as a predictor of 'mention',
Top-1/5/8 exact-concept retrieval at mention positions, intervention coverage = fraction of mention positions routed.
Entity-link accuracy is in the E37 audit (not recomputed). usage: <config A env> python scripts/naacl/e6_abstention.py gx23_s0 --n 300"""
import argparse, io, json, os, sys, time, zipfile, hashlib
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.ground_vlm import GroundEval
from ground.models.ground_vlm import MENTION_STOPLIST
from ground.train.stage2_mllm import build_mention_trie
from ground.eval.harness import git_state
ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--n", type=int, default=300); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--exp", default="E6"); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--tokens", type=int, default=96)
a = ap.parse_args(); t0 = time.time(); R = Path(os.environ["GROUND_RESULTS"]); D = Path(os.environ["GROUND_DATA"])
model = GroundEval(os.environ["GROUND_CKPT"] + "/" + a.ckpt, device=a.device); gm = model.gm; names = gm.tbox.concepts
recs = [json.loads(l) for l in open(D / "grounding_v23" / "coco_dev_regions.jsonl")]; import random; random.Random(a.seed).shuffle(recs); recs = recs[:a.n]
zf = zipfile.ZipFile(D / "coco" / "train2014.zip"); from PIL import Image
trie = build_mention_trie(model.tok, names, stoplist=MENTION_STOPLIST); TEMPLATE = {"assistant", "user", "system"}
last_hs = {}; layers = gm._decoder_layers(); h_handle = layers[-1].register_forward_hook(lambda m, i, o: last_hs.__setitem__("h", (o[0] if isinstance(o, tuple) else o)))
P_m, P_n, hit1, hit5, hit8, nm = [], [], 0, 0, 0, 0
for i, r in enumerate(recs):
    img = Image.open(io.BytesIO(zf.read(f"train2014/{r['file']}"))).convert("RGB")
    cap = model.generate(img, "Describe this image in detail.", max_new_tokens=a.tokens)
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Describe this image in detail."}]}, {"role": "assistant", "content": [{"type": "text", "text": cap}]}]
    text = model.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    from qwen_vl_utils import process_vision_info
    imgs, _ = process_vision_info(msgs); inputs = model.processor(text=[text], images=imgs, return_tensors="pt").to(a.device)
    with torch.no_grad():
        gm.set_batch_context(inputs["input_ids"]); gm.backbone(**inputs, use_cache=False); _, aux = gm.omp.forward_identity(last_hs["h"])
    ids_all = inputs["input_ids"][0].tolist(); top = aux["ids"][0]; rp = aux.get("route_p"); rp = rp[0] if rp is not None else None
    if rp is None: sys.exit("router has no abstention head (route_p); nothing to measure")
    mention = {}; t = 0
    while t < len(ids_all):
        hit = None
        for seq, cid in trie.get(ids_all[t], ()):
            if ids_all[t:t + len(seq)] == list(seq): hit = (len(seq), cid); break
        if hit:
            for q in range(t, t + hit[0]): mention[q] = hit[1]
            t += hit[0]
        else: t += 1
    # caption region only: positions after the last image token
    try: start = max(k for k, tok in enumerate(ids_all) if int(tok) == gm.image_token_id) + 1
    except ValueError: start = 1
    for q in range(max(start, 1), len(ids_all)):
        if q in mention and names[mention[q]] not in TEMPLATE:
            c = mention[q]; k = top[q - 1].tolist(); P_m.append(float(rp[q - 1])); nm += 1; hit1 += k[0] == c; hit5 += c in k[:5]; hit8 += c in k
        elif q not in mention and (q + 1) not in mention:
            P_n.append(float(rp[q - 1]))
    if (i + 1) % 50 == 0: print(f"  {i+1}/{len(recs)} {time.time()-t0:.0f}s", flush=True)
h_handle.remove(); Pm, Pn = np.array(P_m), np.array(P_n)
def ece(p, y, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1); return float(sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any()))
p_all = np.concatenate([Pm, Pn]); y_all = np.concatenate([np.ones_like(Pm), np.zeros_like(Pn)])
abst = p_all <= 0.5; prec_abst = float(((y_all == 0) & abst).sum() / max(abst.sum(), 1)); rec_abst = float(((y_all == 0) & abst).sum() / max((y_all == 0).sum(), 1))
m = {"n_images": len(recs), "mention_positions": int(nm), "nonmention_positions": int(len(Pn)), "mention_mean_p": float(Pm.mean()), "nonmention_mean_p": float(Pn.mean()),
     "mention_routed_frac(p>0.5)": float((Pm > 0.5).mean()), "nonmention_routed_frac(p>0.5)": float((Pn > 0.5).mean()), "abstention_precision": prec_abst, "abstention_recall": rec_abst,
     "ece_p_as_mention_predictor": ece(p_all, y_all), "auc_mention_vs_nonmention": float(((np.argsort(np.argsort(p_all))[y_all == 1].sum() - nm * (nm - 1) / 2) / max(nm * len(Pn), 1))),
     "top1_acc_at_mention": hit1 / max(nm, 1), "top5_acc_at_mention": hit5 / max(nm, 1), "top8_acc_at_mention": hit8 / max(nm, 1), "intervention_coverage(mention routed)": float((Pm > 0.5).mean()),
     "p_quantiles_mention": [float(np.quantile(Pm, q)) for q in (0.1, 0.5, 0.9)], "p_quantiles_nonmention": [float(np.quantile(Pn, q)) for q in (0.1, 0.5, 0.9)]}
out = R / a.exp / f"{a.exp}_{a.ckpt}_abstention_n{len(recs)}_s{a.seed}"; out.mkdir(parents=True, exist_ok=True)
man = {"run_id": out.name, "exp": a.exp, "model": f"ground_{a.ckpt}", "benchmark": "abstention", "n": len(recs), "seed": a.seed, "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "wall_s": time.time() - t0, "ground_env": {k: v for k, v in os.environ.items() if k.startswith("GROUND_")}}
blob = json.dumps({"manifest": man, "metrics": m}, indent=1); (out / "metrics.json").write_text(blob); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(blob.encode()).hexdigest()[:16])
print(json.dumps(m, indent=1)); print("→", out)
