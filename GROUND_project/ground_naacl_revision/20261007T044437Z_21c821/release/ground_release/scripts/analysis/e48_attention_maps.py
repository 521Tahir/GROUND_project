"""E48 — AGCA attention heatmaps (advisor §5). For DEV COCO-train images whose gold caption mentions one
of the probe concepts, teacher-force the caption with eager attention and record, at the AGCA layers
(25, 26), the attention from the decoder position that emits the mention to the visual cells —
(a) with the ontology bias (deployed λ) and (b) with λ = 0 — plus the AGCA bias map itself and the
ABox entities. Saved as npz per image for plotting (scripts/figures/fig_attention.py)."""
import argparse, hashlib, io, json, os, sys, time, zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.ground_vlm import GroundEval, MENTION_STOPLIST, infer_visual_grid
from ground.eval.chair import load_chair_annotations
from ground.eval.harness import git_state
from ground.train.stage2_mllm import build_mention_trie
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--n", type=int, default=300); ap.add_argument("--max-images", type=int, default=24); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--name", default="ground_gx23"); ap.add_argument("--device", default="cuda:0"); a = ap.parse_args(); t0 = time.time()
assert os.environ.get("GROUND_ATTN_IMPL") == "eager" and os.environ.get("GROUND_AGCA_CAPTURE") == "1"
R = Path(os.environ["GROUND_RESULTS"]); D = Path(os.environ["GROUND_DATA"])
PROBES = ["dog", "cat", "person", "man", "woman", "car", "bus", "pizza", "chair", "bird", "horse", "giraffe", "elephant", "boat", "bench"]
model = GroundEval(a.ckpt, device=a.device); gm = model.gm; names = gm.tbox.concepts; c2i = gm.tbox.c2i
probe_ids = {c2i[p] for p in PROBES if p in c2i}
trie = build_mention_trie(model.tok, names, stoplist=MENTION_STOPLIST)
ann = load_chair_annotations(D / "coco", n=a.n, seed=a.seed, split="dev"); zimg = zipfile.ZipFile(D / "coco" / "train2014.zip")
zann = zipfile.ZipFile(D / "coco" / "annotations_trainval2014.zip"); caps = {}
for c in json.loads(zann.read("annotations/captions_train2014.json"))["annotations"]: caps.setdefault(c["image_id"], c["caption"].strip())
from PIL import Image
from qwen_vl_utils import process_vision_info
out = R / "E48" / f"E48_{a.name}_attention_s{a.seed}"; out.mkdir(parents=True, exist_ok=True)
layers_idx = list(gm.cfg.agca_layers); lam_dep = float(gm.cfg.lam); kept = 0; index = []
for i, r in enumerate(ann):
    if kept >= a.max_images: break
    cap = caps.get(r["image_id"]);
    if not cap: continue
    img = Image.open(io.BytesIO(zimg.read(f"train2014/{r['file_name']}"))).convert("RGB")
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Describe this image in detail."}]}, {"role": "assistant", "content": [{"type": "text", "text": cap}]}]
    text = model.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False); imgs, _ = process_vision_info(msgs)
    inp = model.processor(text=[text], images=imgs, return_tensors="pt").to(a.device)
    ids = inp["input_ids"][0].tolist(); vm = (inp["input_ids"][0] == gm.image_token_id); vpos = vm.nonzero().squeeze(-1)
    thw = inp.get("image_grid_thw"); g = infer_visual_grid(thw[0].tolist() if thw is not None else None, int(vm.sum()))
    if g is None: continue
    mentions = []; t = 0
    while t < len(ids):
        hit = None
        for seq, cid in trie.get(ids[t], ()):
            if ids[t:t + len(seq)] == list(seq): hit = (len(seq), cid); break
        if hit and hit[1] in probe_ids and t > 0: mentions.append((t - 1, hit[1]))
        t += hit[0] if hit else 1
    if not mentions: continue
    rec = {"image_id": r["image_id"], "file_name": r["file_name"], "caption": cap, "grid": g, "mentions": [(q, names[c]) for q, c in mentions], "layers": layers_idx}
    maps = {}
    for lam in (lam_dep, 0.0):
        gm.cfg.lam = lam; gm._ctx.pop("agca_bias", None)
        with torch.no_grad():
            gm.set_batch_context(inp["input_ids"]); o = gm.backbone(**inp, use_cache=False, output_attentions=True)
        for li in layers_idx:
            att = o.attentions[li][0].float()                         # [heads, T, T]
            for q, c in mentions:
                maps[f"attn_lam{lam}_L{li}_q{q}"] = att[:, q, vpos].mean(0).cpu().numpy().reshape(g)
        if lam == lam_dep and gm._ctx.get("agca_bias"):
            for k_, li in enumerate(layers_idx):
                b = gm._ctx["agca_bias"][k_] if k_ < len(gm._ctx["agca_bias"]) else None
                if b is not None:
                    for q, c in mentions: maps[f"bias_L{li}_q{q}"] = b.float().cpu()[q, vpos.cpu()].numpy().reshape(g)
    gm.cfg.lam = lam_dep
    with torch.no_grad():   # ABox entities for overlay (prefill via generate of 1 token)
        model.generate(img, "Describe this image in detail.", max_new_tokens=1)
    ab = gm._ctx.get("abox"); rec["entities"] = [{"concept": names[e.concept], "prob": float(e.prob), "bbox": list(e.bbox)} for e in (ab.entities if ab else [])][:12]
    np.savez_compressed(out / f"img{r['image_id']}.npz", **maps); img.save(out / f"img{r['image_id']}.jpg", quality=90)
    index.append(rec); kept += 1
    print(f"  kept {kept}: {r['image_id']} {rec['mentions'][:3]} ({time.time()-t0:.0f}s)", flush=True)
json.dump(index, open(out / "index.json", "w"), indent=1)
m = {"n_images": kept, "layers": layers_idx, "lambda_deployed": lam_dep, "probes": PROBES}
man = {"run_id": out.name, "exp": "E48", "model": a.name, "model_source": a.ckpt, "benchmark": "attention_maps", "n": kept, "seed": a.seed, "git": git_state(Path(os.environ["GROUND_ROOT"])),
       "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0, "ground_env": {k: v for k, v in os.environ.items() if k.startswith("GROUND_")}}
js = json.dumps({"manifest": man, "metrics": m}, indent=1); (out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
print(json.dumps(m, indent=1)); print("→", out)
