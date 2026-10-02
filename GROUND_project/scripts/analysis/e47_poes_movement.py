"""E47 — hidden-state movement under POES (advisor §4). The deployed model runs at POES scale 0 (identity);
this analysis evaluates the trained step at scale ×1 (GROUND_POES_ETA=1, full path) on DEV COCO-train
captions (teacher-forced) and records, for every lexicon-mention position: cosine(h, h'), ‖h'−h‖/‖h‖,
the box energy E_box(P(h), C) and E_box(P(h'), C) for the routed concept C, and whether P(h') moved
inside B(C). Output npz + metrics; plotted by scripts/figures/fig_poes.py."""
import argparse, hashlib, io, json, os, sys, time, zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.ground_vlm import GroundEval, MENTION_STOPLIST
from ground.eval.chair import load_chair_annotations
from ground.eval.harness import git_state
from ground.train.stage2_mllm import build_mention_trie
from ground.geometry import boxes
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--n", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--name", default="ground_gx23"); ap.add_argument("--device", default="cuda:0"); a = ap.parse_args(); t0 = time.time()
assert os.environ.get("GROUND_POES_ETA", "0") != "0" and os.environ.get("GROUND_OMP_FASTPATH", "2") == "0", "run with GROUND_POES_ETA=1 GROUND_OMP_FASTPATH=0"
R = Path(os.environ["GROUND_RESULTS"]); D = Path(os.environ["GROUND_DATA"])
model = GroundEval(a.ckpt, device=a.device); gm = model.gm; names = gm.tbox.concepts
trie = build_mention_trie(model.tok, names, stoplist=MENTION_STOPLIST)
ann = load_chair_annotations(D / "coco", n=a.n, seed=a.seed, split="dev")
zann = zipfile.ZipFile(D / "coco" / "annotations_trainval2014.zip"); caps = {}
for c in json.loads(zann.read("annotations/captions_train2014.json"))["annotations"]: caps.setdefault(c["image_id"], c["caption"].strip())
zimg = zipfile.ZipFile(D / "coco" / "train2014.zip")
from PIL import Image
from qwen_vl_utils import process_vision_info
layers = gm._decoder_layers(); cap_io = {}
def hook(m, i, o): cap_io["h_in"] = (o[0] if isinstance(o, tuple) else o)          # output of the layer BEFORE the OMP hook ran? no:
# the OMP hook is registered on the last layer and returns h_out; a second hook registered AFTER it sees h_out.
# To get h (pre-POES) we read the hook's own capture: the OMP module stores last_x; so we re-run project on both.
pre = {}
def pre_hook(m, i, o): pre["h"] = (o[0] if isinstance(o, tuple) else o).detach().clone()
# hooks run in registration order: insert ours at the front so it sees the un-steered output
hp = layers[-1].register_forward_hook(pre_hook, prepend=True); hpost = layers[-1].register_forward_hook(lambda m, i, o: cap_io.__setitem__("h_out", (o[0] if isinstance(o, tuple) else o).detach()))
cos, rel, e_before, e_after, inside_b, inside_a, pt_all, cids_all = [], [], [], [], [], [], [], []
man_m = gm.manifold
for i, r in enumerate(ann):
    cap = caps.get(r["image_id"]);
    if not cap: continue
    img = Image.open(io.BytesIO(zimg.read(f"train2014/{r['file_name']}"))).convert("RGB")
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Describe this image in detail."}]}, {"role": "assistant", "content": [{"type": "text", "text": cap}]}]
    text = model.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False); imgs, _ = process_vision_info(msgs)
    inp = model.processor(text=[text], images=imgs, return_tensors="pt").to(a.device)
    with torch.no_grad():
        gm.set_batch_context(inp["input_ids"]); gm.backbone(**inp, use_cache=False)
        h0 = pre["h"][0].float(); h1 = cap_io["h_out"][0].float()
        ids_r, w_r = gm.omp.router(pre["h"]); rp = getattr(gm.omp.router, "last_route_p", None)
        x0, _, _ = gm.omp.project(pre["h"].float(), ids_r); x1, _, _ = gm.omp.project(cap_io["h_out"].float(), ids_r)
    ids = inp["input_ids"][0].tolist(); t = 0
    while t < len(ids):
        hit = None
        for seq, cid in trie.get(ids[t], ()):
            if ids[t:t + len(seq)] == list(seq): hit = (len(seq), cid); break
        if hit and t > 0 and int(ids[t - 1]) != gm.image_token_id:
            q = t - 1; c = int(ids_r[0, q, 0]); cc = torch.tensor([c], device=a.device)
            cen, off = man_m.cen[cc].float(), man_m.off[cc].float()
            cos.append(float(torch.nn.functional.cosine_similarity(h0[q], h1[q], dim=0))); rel.append(float((h1[q] - h0[q]).norm() / (h0[q].norm() + 1e-6)))
            eb = float(boxes.box_energy(x0[0, q:q+1], cen, off, tau=man_m.tau_box).sum()); ea = float(boxes.box_energy(x1[0, q:q+1], cen, off, tau=man_m.tau_box).sum())
            e_before.append(eb); e_after.append(ea)
            inside_b.append(bool(boxes.margin_membership(x0[0, q], cen[0], off[0], 0.0))); inside_a.append(bool(boxes.margin_membership(x1[0, q], cen[0], off[0], 0.0)))
            pt_all.append(float(rp[0, q]) if rp is not None else -1); cids_all.append(c)
            t += hit[0]
        else: t += 1
    if (i + 1) % 25 == 0: print(f"  {i+1}/{len(ann)} mentions={len(cos)} ({time.time()-t0:.0f}s)", flush=True)
hp.remove(); hpost.remove()
out = R / "E47" / f"E47_{a.name}_poes_movement_n{len(ann)}_s{a.seed}"; out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / "movement.npz", cos=np.array(cos), rel=np.array(rel), e_before=np.array(e_before), e_after=np.array(e_after), inside_before=np.array(inside_b), inside_after=np.array(inside_a), p=np.array(pt_all), cid=np.array(cids_all))
m = {"n_mentions": len(cos), "cos_mean": float(np.mean(cos)), "cos_p05": float(np.percentile(cos, 5)), "rel_step_mean": float(np.mean(rel)), "rel_step_p95": float(np.percentile(rel, 95)),
     "box_energy_before_mean": float(np.mean(e_before)), "box_energy_after_mean": float(np.mean(e_after)), "frac_energy_decreased": float(np.mean(np.array(e_after) < np.array(e_before))),
     "inside_box_before": float(np.mean(inside_b)), "inside_box_after": float(np.mean(inside_a)), "poes_eta_mult": os.environ.get("GROUND_POES_ETA"), "note": "deployed scale is 0 (identity); this is the trained step at x1"}
man = {"run_id": out.name, "exp": "E47", "model": a.name, "model_source": a.ckpt, "benchmark": "poes_movement", "n": len(ann), "seed": a.seed, "git": git_state(Path(os.environ["GROUND_ROOT"])),
       "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0, "ground_env": {k: v for k, v in os.environ.items() if k.startswith("GROUND_")}}
js = json.dumps({"manifest": man, "metrics": m}, indent=1); (out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
print(json.dumps(m, indent=1)); print("→", out)
