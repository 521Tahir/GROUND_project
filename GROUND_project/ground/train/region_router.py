"""E18 — region-concept router for the GROUND-X image ABox (ADR-005 §1).

    q(C | v_i)  for every visual-token cell v_i of the frozen backbone

Trained on COCO-train instance boxes mapped to the merged Qwen2.5-VL grid
(patch 14 × merge 2 = 28 px cells of the resized image). Hierarchy-aware
targets per cell: covering concepts and ALL their ⊑* ancestors are positive,
their closed-disjoint concepts are hard negatives, background cells get the
null target. Head per candidate layer L:

    raw_c = <norm(h_v^L), W_anchor[c] + (A B)_c>,   z = standardize_c(raw)
    logit_c = a · z_c + b_c ;   null logit = <norm(h_v), w_∅> + b_∅

so the 30k concepts outside COCO's 79 categories keep the zero-shot lens
signal (POPE AUC 0.80) while the rank-r delta and biases specialise. Layer,
pooling and every threshold are selected on the grounding DEV split
(COCO-train held-out; never COCO-val). Visual states in a causal decoder do
not depend on the following text, so the prompt is immaterial.
"""
from __future__ import annotations

import argparse, io, json, math, os, random, sys, time, zipfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.wrapper import VLM
from ground.models.ground_vlm import image_token_id_of
from ground.modules.router import lexical_anchor
from ground.ontology.store import TBox

PATCH, MERGE = 14, 2


class RegionHead(nn.Module):
    def __init__(self, hidden: int, n: int, rank: int = 64):
        super().__init__()
        self.A = nn.Parameter(torch.randn(hidden, rank) * 0.01)
        self.B = nn.Parameter(torch.zeros(rank, n))
        self.bias = nn.Parameter(torch.zeros(n))
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.w_null = nn.Parameter(torch.zeros(hidden))
        self.b_null = nn.Parameter(torch.tensor(-2.0))

    def forward(self, h: torch.Tensor, anchor: torch.Tensor):
        """h [T,H] (normed, fp32) → (logits [T,N], null [T])"""
        raw = h @ anchor.T + (h @ self.A) @ self.B                 # [T,N]
        z = (raw - raw.mean(-1, keepdim=True)) / (raw.std(-1, keepdim=True) + 1e-6)
        return self.scale * z + self.bias, h @ self.w_null + self.b_null


def cell_labels(boxes, gh, gw):
    """boxes: [(cid, x0,y0,x1,y1) normalised]; grid gh×gw merged cells →
    list (len gh*gw) of sets of covering concept ids (cell centre inside box)."""
    labs = [set() for _ in range(gh * gw)]
    for cid, x0, y0, x1, y1 in boxes:
        c0, c1 = int(x0 * gw), min(gw - 1, int(x1 * gw))
        r0, r1 = int(y0 * gh), min(gh - 1, int(y1 * gh))
        for r in range(r0, r1 + 1):
            cy = (r + 0.5) / gh
            if not (y0 <= cy <= y1):
                continue
            for c in range(c0, c1 + 1):
                cx = (c + 0.5) / gw
                if x0 <= cx <= x1:
                    labs[r * gw + c].add(cid)
    return labs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="16,20,24,27")
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-dev", type=int, default=1500)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--neg", type=int, default=48, help="random negatives per cell")
    ap.add_argument("--hard", type=int, default=16, help="disjoint hard negatives per cell")
    ap.add_argument("--cells-per-img", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--geometry", default=os.environ["GROUND_CKPT"] + "/geometry_s0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--eval-every", type=int, default=5000)
    args = ap.parse_args()
    torch.manual_seed(args.seed); random.seed(args.seed)
    layers = [int(x) for x in args.layers.split(",")]
    t0 = time.time()
    data = Path(os.environ["GROUND_DATA"])
    tb = TBox.load(args.geometry + "/tbox_train_pruned.json")
    names = tb.concepts; N = len(names)
    anc = tb.sub_closure()
    from ground.ontology.disjoint import DisjointOracle
    oracle = DisjointOracle(tb)                      # v4.1.1 implicit Disj*
    vlm = VLM("qwen2_5_vl_7b", device=args.device)
    model, proc, tok = vlm.model, vlm.processor, vlm.tok
    for p in model.parameters():
        p.requires_grad_(False)
    dev = args.device
    anchor = lexical_anchor(model.get_output_embeddings().weight, tok, names).to(dev)
    img_tok = image_token_id_of(model)
    # decoder layers + final norm (same accessors as ground_vlm)
    def find(paths):
        for path in paths:
            obj = model
            try:
                for part in path.split("."):
                    obj = getattr(obj, part)
                return obj
            except AttributeError:
                continue
        raise RuntimeError(paths)
    dec = list(find(("model.language_model.layers", "model.layers")))
    norm = find(("model.language_model.norm", "model.norm"))
    hidden = anchor.shape[1]
    heads = nn.ModuleDict({str(L): RegionHead(hidden, N, args.rank).to(dev) for L in layers})
    opt = torch.optim.Adam(heads.parameters(), lr=args.lr)
    cap = {}
    hooks = [dec[L].register_forward_hook(
        (lambda L: lambda m, i, o: cap.__setitem__(L, (o[0] if isinstance(o, tuple) else o)))(L))
        for L in layers]
    print(f"[load] {time.time()-t0:.0f}s N={N} layers={layers} hidden={hidden}", flush=True)

    zf = zipfile.ZipFile(data / "coco" / "train2014.zip")
    def load_img(file):
        from PIL import Image
        return Image.open(io.BytesIO(zf.read(f"train2014/{file}"))).convert("RGB")

    def visual_states(img):
        """→ dict L → [Tv,H] normed fp32, plus (gh, gw) merged grid."""
        msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                             {"type": "text", "text": "Describe the image."}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        from qwen_vl_utils import process_vision_info
        imgs, _ = process_vision_info(msgs)
        inp = proc(text=[text], images=imgs, padding=True, return_tensors="pt").to(dev)
        cap.clear()
        with torch.no_grad():
            model(**inp)
            vm = (inp["input_ids"][0] == img_tok)
            thw = inp["image_grid_thw"][0].tolist()
            gh, gw = thw[1] // MERGE, thw[2] // MERGE
            out = {L: norm(cap[L][0][vm]).float() for L in layers}
        assert out[layers[0]].shape[0] == gh * gw, (out[layers[0]].shape, gh, gw)
        return out, gh, gw

    recs = [json.loads(l) for l in open(data / os.environ.get("GROUND_GROUNDING_DIR", "grounding") / "coco_train_regions.jsonl")]
    random.Random(args.seed).shuffle(recs); recs = recs[:args.n_train]
    dev_q = [json.loads(l) for l in open(data / os.environ.get("GROUND_GROUNDING_DIR", "grounding") / "dev_presence.jsonl")]
    dev_imgs = sorted({q["image_id"] for q in dev_q})[:args.n_dev]
    dev_set = set(dev_imgs)
    dev_q = [q for q in dev_q if q["image_id"] in dev_set]
    dev_files = {q["image_id"]: q["file"] for q in dev_q}

    def auc(pairs):
        pos = [s for s, g in pairs if g]; neg = [s for s, g in pairs if not g]
        if not pos or not neg: return float("nan")
        return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))

    @torch.no_grad()
    def evaluate():
        heads.eval(); rows = {L: {"max": [], "top8": [], "mean": []} for L in layers}
        byimg = {}
        for q in dev_q:
            byimg.setdefault(q["image_id"], []).append(q)
        for i, iid in enumerate(dev_imgs):
            hs, gh, gw = visual_states(load_img(dev_files[iid]))
            for L in layers:
                lg, _ = heads[str(L)](hs[L], anchor)                 # [Tv,N]
                for q in byimg[iid]:
                    col = lg[:, q["cid"]]
                    rows[L]["max"].append((float(col.max()), q["gold"]))
                    rows[L]["top8"].append((float(col.topk(min(8, col.numel())).values.mean()), q["gold"]))
                    rows[L]["mean"].append((float(col.mean()), q["gold"]))
        heads.train()
        return {L: {k: auc(v) for k, v in d.items()} for L, d in rows.items()}

    # ---- train ----
    step, seen = 0, 0
    best = {"auc": -1}
    if not recs:                         # --n-train 0: zero-shot (anchor lens) DEV reference
        res = evaluate()
        for L in layers:
            print(f"  [dev L{L:02d}] AUC max={res[L]['max']:.3f} top8={res[L]['top8']:.3f} "
                  f"mean={res[L]['mean']:.3f}", flush=True)
        Path(args.out).mkdir(parents=True, exist_ok=True)
        json.dump({"zero_shot": True, "dev": {str(k): v for k, v in res.items()},
                   "n_dev_images": len(dev_imgs)}, open(Path(args.out) / "dev_metrics.json", "w"), indent=1)
        print(f"[done] zero-shot {time.time()-t0:.0f}s", flush=True); return
    for rec in recs:
        try:
            hs, gh, gw = visual_states(load_img(rec["file"]))
        except Exception as e:
            print(f"  [skip] {rec['file']}: {type(e).__name__}", flush=True); continue
        labs = cell_labels(rec["boxes"], gh, gw)
        T = gh * gw
        fg = [i for i in range(T) if labs[i]]; bg = [i for i in range(T) if not labs[i]]
        k = args.cells_per_img
        sel = random.sample(fg, min(len(fg), k // 2)) + random.sample(bg, min(len(bg), k - min(len(fg), k // 2)))
        if not sel:
            continue
        # build sampled targets: for each selected cell, (concept ids, targets)
        cids_l, tg_l, cell_l, null_t = [], [], [], []
        for i in sel:
            pos = set()
            for c in labs[i]:
                pos.add(c); pos |= anc.get(c, set())
            hard = set()
            for c in labs[i]:
                for A in oracle.up[c]:
                    for B in oracle.partners.get(A, ()):
                        bl = oracle.below(B)
                        hard |= set(random.sample(list(bl), min(8, len(bl))))
            hard = list(hard - pos)
            neg = set(random.sample(range(N), args.neg)) - pos
            if hard:
                neg |= set(random.sample(hard, min(args.hard, len(hard))))
            ids = list(pos) + list(neg)
            cids_l += ids; tg_l += [1.0] * len(pos) + [0.0] * len(neg); cell_l += [i] * len(ids)
            null_t.append(0.0 if labs[i] else 1.0)
        cids_t = torch.tensor(cids_l, device=dev); tg_t = torch.tensor(tg_l, device=dev)
        cell_t = torch.tensor(cell_l, device=dev); sel_t = torch.tensor(sel, device=dev)
        null_t = torch.tensor(null_t, device=dev)
        loss = 0.0
        for L in layers:
            lg, nl = heads[str(L)](hs[L], anchor)
            pred = lg[cell_t, cids_t]
            loss = loss + F.binary_cross_entropy_with_logits(pred, tg_t) \
                + 0.5 * F.binary_cross_entropy_with_logits(nl[sel_t], null_t)
        opt.zero_grad(); loss.backward(); opt.step()
        step += 1; seen += 1
        if step % 100 == 0:
            print(f"  step {step} loss={float(loss)/len(layers):.4f} {time.time()-t0:.0f}s "
                  f"({(time.time()-t0)/step:.2f}s/img)", flush=True)
        if step % args.eval_every == 0 or step == len(recs):
            res = evaluate()
            for L in layers:
                print(f"  [dev L{L:02d}] AUC max={res[L]['max']:.3f} top8={res[L]['top8']:.3f} "
                      f"mean={res[L]['mean']:.3f}", flush=True)
            bl = max(layers, key=lambda L: res[L]["top8"])
            if res[bl]["top8"] > best["auc"]:
                best = {"auc": res[bl]["top8"], "layer": bl, "step": step, "dev": res}
                Path(args.out).mkdir(parents=True, exist_ok=True)
                torch.save({"heads": heads.state_dict(), "layers": layers, "rank": args.rank,
                            "best_layer": bl, "dev": res, "n_train": step,
                            "geometry": args.geometry}, Path(args.out) / "region_router.pt")
                json.dump({"best_layer": bl, "dev": {str(k): v for k, v in res.items()},
                           "step": step, "n_dev_images": len(dev_imgs),
                           "n_dev_queries": len(dev_q)}, open(Path(args.out) / "dev_metrics.json", "w"), indent=1)
    for h in hooks: h.remove()
    print(f"[done] best layer {best.get('layer')} dev AUC(top8)={best['auc']:.3f} "
          f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
