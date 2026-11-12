"""E38 — VTI directions on DEV (never test). 70 DEV COCO-train images (grounding DEV split, seed 0).
Textual: for each demo, hidden states of every decoder layer at the LAST token of (a) the gold COCO
caption and (b) the same caption + " There is also a <absent COCO object>." (teacher-forced,
image+prompt+caption); direction_ℓ = rank-1 PCA over the 70 differences (pos − neg) + mean
(icv_utils.obtain_textual_vti). Visual: every vision block's MLP output, mean over tokens, for the
clean image vs the Gaussian-noised image (σ = 0.2 in [0,1] pixel space); direction per block likewise."""
import argparse, json, os, random, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.wrapper import VLM
from ground.eval.chair import load_chair_annotations, COCO_SYNONYMS
from ground.baselines.vti import text_layers, vision_blocks
from ground.eval.harness import git_state
ap = argparse.ArgumentParser(); ap.add_argument("--num-demos", type=int, default=70); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default=str(Path(os.environ["GROUND_CKPT"]) / "vti_directions")); ap.add_argument("--device", default="cuda:0")
a = ap.parse_args(); t0 = time.time(); rng = random.Random(a.seed); torch.manual_seed(a.seed)
D = Path(os.environ["GROUND_DATA"])
vlm = VLM("qwen2_5_vl_7b", device=a.device); model, proc = vlm.model, vlm.processor
ann = load_chair_annotations(D / "coco", n=a.num_demos, seed=a.seed, split="dev")
import io, zipfile
_zann = zipfile.ZipFile(D / "coco" / "annotations_trainval2014.zip")
_caps = json.loads(_zann.read("annotations/captions_train2014.json"))["annotations"]
gold_caps = {}
for c in _caps:
    gold_caps.setdefault(c["image_id"], c["caption"].strip())
_zimg = zipfile.ZipFile(D / "coco" / "train2014.zip")
from PIL import Image
def pca_dir(diffs):
    X = torch.stack(diffs).float(); mean = X.mean(0)
    U, S, V = torch.pca_lowrank(X - mean, q=1, center=False)
    comp = V[:, 0]; comp = comp * torch.sign(comp @ mean) if (comp @ mean) != 0 else comp
    return (comp + mean)                                      # icv_utils: components.sum + mean
tl, vb = text_layers(model), vision_blocks(model)
vis_cache = {}
hs = [blk.mlp.register_forward_hook(lambda m, i, o, k=k: vis_cache.__setitem__(k, o.detach().float().mean(0).cpu())) for k, blk in enumerate(vb)]
text_diffs = [[] for _ in tl]; vis_diffs = [[] for _ in vb]
from qwen_vl_utils import process_vision_info
absent_pool = list(COCO_SYNONYMS.keys())
def states(img, caption):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Describe this image in detail."}]},
            {"role": "assistant", "content": [{"type": "text", "text": caption}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False); imgs, _ = process_vision_info(msgs)
    inp = proc(text=[text], images=imgs, return_tensors="pt").to(a.device)
    with torch.no_grad():
        out = model(**inp, output_hidden_states=True, return_dict=True)
    return [h[0, -1].float().cpu() for h in out.hidden_states[1:]], dict(vis_cache)
for i, r in enumerate(ann):
    img = Image.open(io.BytesIO(_zimg.read(f"train2014/{r['file_name']}"))).convert("RGB")
    pos_cap = gold_caps.get(r["image_id"], "A photo.")
    absent = rng.choice([o for o in absent_pool if o not in set(r["gold_objects"])])
    neg_cap = pos_cap.rstrip(".") + f". There is also a {absent}."
    hp, vclean = states(img, pos_cap); hn, _ = states(img, neg_cap)
    for l in range(len(tl)): text_diffs[l].append(hp[l] - hn[l])
    arr = np.asarray(img).astype(np.float32) / 255.0; noisy = np.clip(arr + np.random.default_rng(a.seed + i).normal(0, 0.2, arr.shape), 0, 1)
    _, vnoise = states(Image.fromarray((noisy * 255).astype(np.uint8)), pos_cap)
    for k in range(len(vb)):
        if k in vclean and k in vnoise and vclean[k].shape == vnoise[k].shape: vis_diffs[k].append(vclean[k] - vnoise[k])
    if (i + 1) % 10 == 0: print(f"  {i+1}/{len(ann)} ({time.time()-t0:.0f}s)", flush=True)
for h in hs: h.remove()
text_dirs = [pca_dir(d) if len(d) >= 2 else None for d in text_diffs]; vis_dirs = [pca_dir(d) if len(d) >= 2 else None for d in vis_diffs]
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
torch.save({"text": text_dirs, "vision": vis_dirs, "num_demos": len(ann), "backbone": "qwen2_5_vl_7b"}, out / "directions.pt")
meta = {"num_demos": len(ann), "text_layers": len(tl), "vision_blocks": len(vb), "demo_source": "grounding DEV split (COCO-train), load_chair_annotations(split='dev')",
        "textual_pairs": "gold caption vs gold caption + injected absent-object sentence", "visual_pairs": "clean vs Gaussian-noised image (sigma 0.2)",
        "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0}
(out / "build_meta.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta, indent=1))
