"""E45 — latent-space evidence (advisor §1). On DEV COCO-train images (grounding DEV split, never
test), teacher-force the gold COCO caption through the frozen backbone with the deployed GROUND
modules and, at the decoder position that EMITS each lexicon mention of a concept under one of five
categories (animal, vehicle, person, furniture, food), save (i) the backbone's last-layer hidden state
h (the 'baseline embedding') and (ii) GROUND's ontology projection x = LN(W_E h) (the deployed
representation that the certificate, S-CRD and AGCA read). Plotting + silhouette / kNN purity happen
offline (scripts/figures/fig_latent.py). Output: npz with h, x, labels, concept ids."""
import argparse, hashlib, io, json, os, sys, time, zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.ground_vlm import GroundEval, MENTION_STOPLIST
from ground.eval.chair import load_chair_annotations
from ground.eval.harness import git_state
from ground.train.stage2_mllm import build_mention_trie
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--n", type=int, default=400); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--name", default="ground_gx23"); ap.add_argument("--device", default="cuda:0"); a = ap.parse_args(); t0 = time.time()
R = Path(os.environ["GROUND_RESULTS"]); D = Path(os.environ["GROUND_DATA"])
CATS = ["animal", "vehicle", "person", "furniture", "food"]
model = GroundEval(a.ckpt, device=a.device); gm = model.gm; tb = gm.tbox; names = tb.concepts; c2i = tb.c2i; anc = gm._anc
cat_ids = {c: c2i[c] for c in CATS}
def category(cid):
    hits = [c for c, i in cat_ids.items() if i == cid or i in anc.get(cid, set())]
    return hits[0] if len(hits) == 1 else None            # concepts under exactly one category
trie = build_mention_trie(model.tok, names, stoplist=MENTION_STOPLIST)
ann = load_chair_annotations(D / "coco", n=a.n, seed=a.seed, split="dev")
zann = zipfile.ZipFile(D / "coco" / "annotations_trainval2014.zip"); caps = {}
for c in json.loads(zann.read("annotations/captions_train2014.json"))["annotations"]: caps.setdefault(c["image_id"], c["caption"].strip())
zimg = zipfile.ZipFile(D / "coco" / "train2014.zip")
from PIL import Image
from qwen_vl_utils import process_vision_info
layers = gm._decoder_layers(); last = {}
hh = layers[-1].register_forward_hook(lambda m, i, o: last.__setitem__("h", (o[0] if isinstance(o, tuple) else o)))
H, X, L, C, P = [], [], [], [], []
for i, r in enumerate(ann):
    cap = caps.get(r["image_id"]);
    if not cap: continue
    img = Image.open(io.BytesIO(zimg.read(f"train2014/{r['file_name']}"))).convert("RGB")
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Describe this image in detail."}]}, {"role": "assistant", "content": [{"type": "text", "text": cap}]}]
    text = model.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False); imgs, _ = process_vision_info(msgs)
    inp = model.processor(text=[text], images=imgs, return_tensors="pt").to(a.device)
    with torch.no_grad():
        gm.set_batch_context(inp["input_ids"]); gm.backbone(**inp, use_cache=False)
        _, aux = gm.omp.forward_identity(last["h"])
    ids = inp["input_ids"][0].tolist(); hs = last["h"][0].float(); x = aux["x_corr"][0].float(); rp = aux.get("route_p"); rp = rp[0] if rp is not None else None
    t = 0
    while t < len(ids):
        hit = None
        for seq, cid in trie.get(ids[t], ()):
            if ids[t:t + len(seq)] == list(seq): hit = (len(seq), cid); break
        if hit and t > 0 and category(hit[1]) is not None and int(ids[t - 1]) != gm.image_token_id:
            H.append(hs[t - 1].cpu().numpy().astype(np.float16)); X.append(x[t - 1].cpu().numpy()); L.append(category(hit[1])); C.append(int(hit[1])); P.append(float(rp[t - 1]) if rp is not None else -1)
            t += hit[0]
        else: t += 1
    if (i + 1) % 50 == 0: print(f"  {i+1}/{len(ann)} mentions={len(L)} ({time.time()-t0:.0f}s)", flush=True)
hh.remove()
out = R / "E45" / f"E45_{a.name}_latent_n{len(ann)}_s{a.seed}"; out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / "states.npz", h=np.stack(H), x=np.stack(X), label=np.array(L), cid=np.array(C), p=np.array(P))
from collections import Counter
m = {"n_images": len(ann), "n_mentions": len(L), "per_category": dict(Counter(L)), "h_dim": int(np.stack(H).shape[1]), "x_dim": int(np.stack(X).shape[1]), "categories": CATS}
man = {"run_id": out.name, "exp": "E45", "model": a.name, "model_source": a.ckpt, "benchmark": "latent", "n": len(ann), "seed": a.seed, "git": git_state(Path(os.environ["GROUND_ROOT"])),
       "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0, "ground_env": {k: v for k, v in os.environ.items() if k.startswith("GROUND_")}}
js = json.dumps({"manifest": man, "metrics": m}, indent=1); (out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
print(json.dumps(m, indent=1)); print("→", out)
