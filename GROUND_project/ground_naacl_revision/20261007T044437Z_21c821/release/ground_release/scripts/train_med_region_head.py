"""Table XVII round C (2026-09-26): trained region head for the medical image ABox.

The zero-shot lexical lens reaches only DEV AUC 0.79 on radiology (0.95 on COCO), and with
that evidence the DEV-fitted fusion defers to the LM. This script trains the SAME RegionHead
the method already defines (ground/train/region_router.py; METHODOLOGY 4.0.2 — the COCO
router was trained, then replaced by the lens because it was no better there) on
SLAKE TRAIN-split supervision only:
  positives  = organs present in the image's segmentation mask (masks are precise: 0/485
               disagreements with human "yes" answers) ∪ human "yes" existence answers;
  negatives  = human "no" existence answers ∪ mask-vocabulary concepts that belong to a
               DIFFERENT body location than the image (absent by construction).
Mask-absent same-location organs are NOT used as negatives (masks are incomplete).
The head starts AT the calibrated lens (B = 0, scale/bias = lens calibration) and is
early-stopped on held-out SLAKE VALIDATION existence questions (+ the 45 VQA-RAD train rows
on non-test images); it replaces the lens only if held-out AUC improves. No test split is read.

Output: region_router.pt in the lens format (drop-in for GROUND_ABOX) + dev_metrics.json.
usage: GROUND_TBOX=... python scripts/train_med_region_head.py --layer 24 --lens $GROUND_CKPT/region_router_med_L24/region_router.pt --out $GROUND_CKPT/region_router_med_trained
"""
import argparse, json, os, re, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.wrapper import VLM
from ground.models.ground_vlm import image_token_id_of
from ground.modules.router import lexical_anchor
from ground.ontology.store import TBox
from ground.train.region_router import RegionHead

ap = argparse.ArgumentParser()
ap.add_argument("--layer", type=int, default=24)
ap.add_argument("--lens", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--rank", type=int, default=64)
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=1e-2)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--cell-weight", type=float, default=0.0,
                help="v2 (2026-09-26): weight of the dense per-cell mask loss (0 = image-level only)")
ap.add_argument("--fold", type=int, default=-1, help="v3 cross-fitting: hold out train fold k (md5 % nfolds)")
ap.add_argument("--nfolds", type=int, default=5)
ap.add_argument("--dev-half", default="all", choices=["all", "A"],
                help="v2: early-stop on half A of the English SLAKE-val images only; half B + VQA-RAD "
                     "rows are left for the fusion fit (written to <out>/dev_split.json)")
args = ap.parse_args()
torch.manual_seed(args.seed); np.random.seed(args.seed)
t0 = time.time()
D = Path(os.environ["GROUND_DATA"]); S = D / "medvqa" / "slake"
tb = TBox.load(os.environ["GROUND_TBOX"]); c2i = tb.c2i; N = len(tb.concepts)


def norm(s):
    s = s.lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 >]", " ", s)).strip()


# ---------------------------------------------------------------- labels
mask_lab = {}
for l in open(S / "mask.txt"):
    p = l.strip().split(":")
    if len(p) == 2 and p[0].strip().isdigit():
        mask_lab[int(p[0])] = norm(p[1])
mask_vocab = {v for v in mask_lab.values() if v in c2i}
PAT = [r"^does the (?:picture|image) contain (?:a |an |any )?(.+?)\??$",
       r"^(?:is|are) there (?:a |an |any )?(.+?)(?: in (?:the|this) (?:picture|image).*)?\??$",
       r"^is (?:a |an |the )?(.+?) (?:present|visible|included|shown) in (?:the|this) (?:picture|image)\??$"]


def qa_rows(split):
    out = []
    for r in json.load(open(S / f"{split}.json")):
        if r.get("q_lang") != "en" or norm(r["answer"]) not in ("yes", "no"):
            continue
        q = norm(r["question"]); hit = None
        for p in PAT:
            m = re.match(p, q)
            if m:
                hit = m.group(1).strip(); break
        if hit in c2i:
            out.append((r["img_name"], c2i[hit], int(norm(r["answer"]) == "yes")))
    return out


from PIL import Image
def mask_present(img_name):
    m = np.array(Image.open(S / "imgs" / img_name.split("/")[0] / "mask.png"))
    m = m[..., 0] if m.ndim == 3 else m
    return {c2i[mask_lab[v]] for v in np.unique(m) if v in mask_lab and mask_lab[v] in c2i}


train_meta = {}
for r in json.load(open(S / "train.json")):
    if r.get("q_lang") == "en":
        train_meta[r["img_name"]] = r.get("location", "")
loc_vocab = {}
for img, loc in train_meta.items():
    loc_vocab.setdefault(loc, set()).update(mask_present(img))
labels = {img: {} for img in train_meta}                        # img -> {cid: 0/1}
for img, loc in train_meta.items():
    for c in mask_present(img):
        labels[img][c] = 1
    other = set().union(*[v for k, v in loc_vocab.items() if k != loc]) - loc_vocab.get(loc, set())
    for c in other:
        labels[img].setdefault(c, 0)
for img, c, g in qa_rows("train"):
    if img in labels:
        labels[img][c] = g                                      # human answer wins
import hashlib as _hl0
_fold = lambda img: int(_hl0.md5(img.split("/")[0].encode()).hexdigest(), 16) % args.nfolds
oof_imgs = sorted(img.split("/")[0] for img in labels if args.fold >= 0 and _fold(img) == args.fold)
if args.fold >= 0:
    labels = {img: v for img, v in labels.items() if _fold(img) != args.fold}   # held-out fold
# 2026-09-26: SLAKE reuses images across train/validation (130 shared across languages) —
# DEV keeps only validation images that are NOT training images, so early stopping and τ_e
# are measured on images the head never saw.
dev = [r for r in qa_rows("validation") if r[0] not in train_meta]
import hashlib as _hl
_half = lambda img: int(_hl.md5(img.split("/")[0].encode()).hexdigest(), 16) % 2   # 0 = A, 1 = B
dev_B_imgs = sorted({r[0].split("/")[0] for r in dev if _half(r[0]) == 1})
if args.dev_half == "A":
    dev = [r for r in dev if _half(r[0]) == 0]
rad = [json.loads(l) for l in open(D / "grounding_med" / "dev_presence.jsonl") if '"vqa_rad"' in l]
if args.dev_half == "A":
    rad = []                       # VQA-RAD rows are reserved for the fusion fit
print(f"[labels] train images {len(labels)}, labelled pairs {sum(len(v) for v in labels.values())} "
      f"(pos {sum(sum(v.values()) for v in labels.values())}); dev SLAKE-val {len(dev)} + VQA-RAD {len(rad)}", flush=True)

# ---------------------------------------------------------------- features
vlm = VLM("qwen2_5_vl_7b", device=args.device); model, proc, tok = vlm.model, vlm.processor, vlm.tok
anchor = lexical_anchor(model.get_output_embeddings().weight, tok, tb.concepts).to(args.device).float()
img_tok = image_token_id_of(model)
dec = model.model.language_model.layers; fnorm = model.model.language_model.norm
cap = {}
hook = dec[args.layer].register_forward_hook(lambda m, i, o: cap.__setitem__("hs", o[0] if isinstance(o, tuple) else o))
from qwen_vl_utils import process_vision_info


@torch.no_grad()
def feats(path):
    img = Image.open(path).convert("RGB")
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Describe the image."}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ims, _ = process_vision_info(msgs)
    inp = proc(text=[text], images=ims, padding=True, return_tensors="pt").to(args.device)
    model(**inp)
    vm = inp["input_ids"][0] == img_tok
    thw = inp["image_grid_thw"][0]
    GRID[str(path)] = (int(thw[1]) // 2, int(thw[2]) // 2)
    return fnorm(cap["hs"][0][vm]).float().half().cpu()        # [T, H]


F = {}; GRID = {}
paths = {img: S / "imgs" / img for img in labels}
paths.update({img: S / "imgs" / img for img, _, _ in dev})
paths.update({r["path"]: Path(r["path"]) for r in rad})
for k, (img, p) in enumerate(paths.items()):
    F[img] = feats(p)
    if k % 100 == 0:
        print(f"  features {k}/{len(paths)} {time.time()-t0:.0f}s", flush=True)
hook.remove(); del model; torch.cuda.empty_cache()

# ---------------------------------------------------------------- v2 dense cell targets
# For an organ annotated in the image's mask, cells covered >= 50% are positives and cells with
# no coverage are negatives (the mask of an annotated organ is complete for that organ);
# partially covered cells are ignored. Cross-location concepts are negative at every cell.
CELL = {}
if args.cell_weight > 0:
    inv = {}
    for v, n in mask_lab.items():
        if n in c2i:
            inv.setdefault(c2i[n], []).append(v)
    for img in labels:
        gh, gw = GRID[str(S / "imgs" / img)]
        m = np.array(Image.open(S / "imgs" / img.split("/")[0] / "mask.png"))
        m = m[..., 0] if m.ndim == 3 else m
        cids, cols = [], []
        for c, g in labels[img].items():
            if g == 1 and c in inv:
                cov = np.array(Image.fromarray((np.isin(m, inv[c]) * 255).astype(np.uint8))
                               .resize((gw, gh), Image.BOX), dtype=np.float32) / 255.0
                t = np.full(cov.shape, -1.0, dtype=np.float32); t[cov >= 0.5] = 1.0; t[cov == 0] = 0.0
                cids.append(c); cols.append(t.reshape(-1))
            elif g == 0:
                cids.append(c); cols.append(np.zeros(gh * gw, dtype=np.float32))
        if cids and F[img].shape[0] == gh * gw:
            CELL[img] = (cids, torch.tensor(np.stack(cols, 1)))
    print(f"[cells] dense targets for {len(CELL)} images", flush=True)

# ---------------------------------------------------------------- head (init = lens)
lens = torch.load(args.lens, map_location="cpu"); cal = lens["calibration"]
H = anchor.shape[1]
head = RegionHead(H, N, rank=args.rank).to(args.device)
with torch.no_grad():
    head.A.normal_(0, 0.01); head.B.zero_()
    head.scale.fill_(cal["a"]); head.bias.fill_(-cal["a"] * cal["z0"])
    head.w_null.zero_(); head.b_null.fill_(-10.0)


def img_logit(h, cids):
    lg, _ = head(h.to(args.device).float(), anchor)            # [T, N]
    col = lg[:, cids]                                           # [T, k]
    return col.topk(min(8, col.shape[0]), dim=0).values.mean(0)  # top-8 mean, as the lens


def auc(s, y):
    s, y = np.asarray(s), np.asarray(y); pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))


@torch.no_grad()
def dev_eval():
    s, y = [], []
    for img, c, g in dev:
        s.append(float(img_logit(F[img], [c])[0])); y.append(g)
    for r in rad:
        s.append(float(img_logit(F[r["path"]], [r["cid"]])[0])); y.append(r["gold"])
    return auc(s, y), s, y


base_auc, _, _ = dev_eval()
print(f"[dev] lens-initialised head AUC {base_auc:.3f}", flush=True)
opt = torch.optim.AdamW([head.A, head.B, head.bias, head.scale], lr=args.lr, weight_decay=args.wd)
imgs = list(labels)
best = (base_auc, {k: v.detach().clone() for k, v in head.state_dict().items()}, 0)
for ep in range(args.epochs):
    np.random.shuffle(imgs); tot = 0.0
    for img in imgs:
        lab = labels[img]
        if not lab:
            continue
        cids = list(lab); y = torch.tensor([lab[c] for c in cids], dtype=torch.float32, device=args.device)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(img_logit(F[img], cids), y)
        if args.cell_weight > 0 and img in CELL:
            cc, tt = CELL[img]; tt = tt.to(args.device)
            lg, _ = head(F[img].to(args.device).float(), anchor)
            z = lg[:, cc]; keep = tt >= 0
            if keep.any():
                loss = loss + args.cell_weight * torch.nn.functional.binary_cross_entropy_with_logits(z[keep], tt[keep])
        opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
    a, _, _ = dev_eval()
    if a > best[0]:
        best = (a, {k: v.detach().clone() for k, v in head.state_dict().items()}, ep + 1)
    print(f"ep {ep+1:3d} train_bce {tot/len(imgs):.4f} dev_auc {a:.3f} (best {best[0]:.3f} @ ep {best[2]})", flush=True)
head.load_state_dict(best[1])
a, s, y = dev_eval()
# τ_e on the max-cell probability, as lens_calibrate does (DEV only)
p = 1 / (1 + np.exp(-np.asarray(s))); y = np.asarray(y); bf = (0, 0.5)
for t in np.linspace(0.05, 0.95, 91):
    pr = p >= t; tp = (pr & (y == 1)).sum(); fp = (pr & (y == 0)).sum(); fn = (~pr & (y == 1)).sum()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    if f1 > bf[0]:
        bf = (f1, float(t))
bf = (float(bf[0]), float(bf[1])); a = float(a)   # plain floats: the loader uses safe torch.load
res = {"trained": True, "layer": args.layer, "rank": args.rank, "auc_top8": a, "lens_auc_top8": base_auc,
       "best_epoch": best[2], "tau_e": bf[1], "dev_presence_f1_at_tau": bf[0], "a": cal["a"], "z0": cal["z0"],
       "n_train_images": len(labels), "n_dev": len(y), "seed": args.seed,
       "cell_weight": args.cell_weight, "dev_half": args.dev_half}
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
torch.save({"heads": {f"{args.layer}.{k}": v.cpu() for k, v in head.state_dict().items()}, "layers": [args.layer],
            "rank": args.rank, "best_layer": args.layer, "dev": {args.layer: {"top8": a}}, "calibration": res,
            "geometry": os.environ["GROUND_TBOX"]}, out / "region_router.pt")
json.dump({"best_layer": args.layer, "calibration": res}, open(out / "dev_metrics.json", "w"), indent=1)
json.dump({"fusion_half_B_slake_val_images": dev_B_imgs, "oof_images": oof_imgs, "fold": args.fold},
          open(out / "dev_split.json", "w"), indent=1)
print(json.dumps(res, indent=1)); print(f"[done] {time.time()-t0:.0f}s", flush=True)
