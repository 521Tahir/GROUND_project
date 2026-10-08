"""E3 — targeted axiom intervention (fixed geometry, symbolic channel only), DEV images (COCO train2014 grounding DEV split).

For each target concept C (with >= n DEV images containing a C box) and each image, we ask yes/no claims and
generate a short caption under four ontology conditions with weights, geometry, image, prompt, decoding and
router FIXED (only the logic the model consumes is swapped: axiom index, closures, disjointness oracle):
  T0     original deployed T_train
  T_rel  relevant removal: all direct parent edges of C removed  -> anc(C) changes (verified)
  T_irr  matched irrelevant removal: direct parent edges of an unrelated concept U* with the closest descendant
         count removed -> anc(C) unchanged (verified), U* absent from every selected image
  T_noop redundant removal (if C has a parent edge whose target stays entailed through another parent) -> closure
         unchanged (verified); separate no-op control
  T_rest restoration of T0 -> outputs must be identical to T0 (checked)
Claims (common prefix = the question; teacher-forced target log-odds = pre-fusion margin m_t = log P(yes)-log P(no)
at the answer position, read from the claim branch; fused P(yes) and parsed answer also recorded):
  dep      "Is there a <D> in the image?"  D = named ancestor of C (gold YES, C present)
  self     "Is there a <C> in the image?"  (gold YES)
  coexist  "Is there a <E> in the image?"  E = a concept closed-disjoint with C that also has a box in the SAME image
           (different-entity coexistence; gold YES; must not change under C-edits)
  unrel    "Is there a <U> in the image?"  U from a fixed list, absent from the image boxes (gold NO; stability)
Free generation: caption (64 new tokens) under T0 / T_rel / T_irr; mention rates of D, C, E and retention of
COCO-gold objects (box concepts) are reported. Challenge results are reported separately from benchmark averages.
usage (config-A env prefix as for ground_gx23s): python scripts/naacl/e3_axiom_intervention.py gx23_s0 --seed 0 --n 40 --exp E3
"""
import argparse, collections, importlib.util, io, json, os, random, sys, time, zipfile, hashlib
from pathlib import Path
import torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.ground_vlm import GroundEval
from ground.ontology.store import TBox
from ground.ontology.disjoint import DisjointOracle
from ground.eval import answers as A
from ground.eval.harness import git_state
spec = importlib.util.spec_from_file_location("ais", Path(os.environ["GROUND_ROOT"]) / "scripts" / "diag" / "ais.py"); ais = importlib.util.module_from_spec(spec); spec.loader.exec_module(ais)
swap_logic = ais.swap_logic

ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n", type=int, default=40)
ap.add_argument("--concepts", default="zebra,giraffe,dog,cat,bus,pizza,elephant,boat"); ap.add_argument("--unrelated", default="cup,clock,book,umbrella")
ap.add_argument("--exp", default="E3"); ap.add_argument("--method-name", default="ground_gx23s"); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--caption-tokens", type=int, default=64)
ap.add_argument("--captions-only", action="store_true", help="skip yes/no claims (use with the config-B env so S-CRD is active)"); ap.add_argument("--claims-only", action="store_true")
ap.add_argument("--recompiled-geometry", default=None, help="E3b: dir with geometry.pt + tbox_train_pruned.json from a Stage-I refit; replaces the manifold, the consumed logic and REFITS the compatibility signatures (router/projection/AGCA weights fixed)")
ap.add_argument("--single-condition", action="store_true", help="E3b: run only the T0 condition of the loaded (possibly recompiled) geometry/logic")
args = ap.parse_args(); t0 = time.time(); rng = random.Random(args.seed)
R = Path(os.environ["GROUND_RESULTS"]); data = Path(os.environ["GROUND_DATA"]); G = data / os.environ.get("GROUND_GROUNDING_DIR", "grounding_v23")
model = GroundEval(os.environ["GROUND_CKPT"] + "/" + args.ckpt, device=args.device); gm = model.gm
tb_orig = gm.tbox            # case construction (ancestors D, coexistence partners E) always uses the DEPLOYED T-Box
recomp_info = None
if args.recompiled_geometry:
    gdir = Path(args.recompiled_geometry); g = torch.load(gdir / "geometry.pt", map_location="cpu", weights_only=False)
    dev_ = next(gm.backbone.parameters()).device
    gm.manifold.load_state_dict({k: v.to(dev_) for k, v in g["state_dict"].items()})       # recompiled boxes/cones replace the frozen ones
    tb_new = TBox.load(gdir / "tbox_train_pruned.json"); assert list(tb_new.concepts) == list(gm.tbox.concepts)
    swap_logic(gm, tb_new)
    from ground.modules.agca import DisjointIndex
    t_sig = time.time(); err = gm.signatures.fit(gm.manifold, iters=1500, pairs_per_iter=8192, disj=DisjointIndex.from_tbox(tb_new, dev_)) if getattr(gm, "signatures", None) is not None else None
    if getattr(gm, "agca", None) is not None: gm.agca.disj = DisjointIndex.from_tbox(tb_new, dev_)
    recomp_info = {"geometry_dir": str(gdir), "stage1_metrics": json.load(open(gdir / "stage1_metrics.json")) if (gdir / "stage1_metrics.json").exists() else None, "signature_refit_rmse": (float(err) if err is not None else None), "signature_refit_s": time.time() - t_sig,
                   "tbox_sha": hashlib.sha256((gdir / "tbox_train_pruned.json").read_bytes()).hexdigest()[:16], "n_sub": len(tb_new.sub), "n_disj": len(tb_new.disj), "n_role": len(tb_new.role_ax)}
    print(f"[E3b] recompiled geometry loaded from {gdir}; signatures refit rmse={err}", flush=True)
tb = gm.tbox; names = tb.concepts; idx = {n: i for i, n in enumerate(names)}
anc0 = tb_orig.sub_closure(); oracle0 = DisjointOracle(tb_orig)      # E3b: cases defined on the original ontology even when the consumed logic is edited
desc = collections.defaultdict(set)
for c, ups in anc0.items():
    for u in ups: desc[u].add(c)
cats = json.load(open(G / "categories.json")); recs = [json.loads(l) for l in open(G / "coco_dev_regions.jsonl")]
zf = zipfile.ZipFile(data / "coco" / "train2014.zip"); from PIL import Image
suffix = " Answer the question using a single word or phrase."
try:
    from ground.eval.captions import PROMPT as CAP_PROMPT
except Exception:
    CAP_PROMPT = "Please describe this image in detail."
PREF_ANC = ["animal", "vehicle", "food", "mammal", "conveyance", "craft", "dish", "nutriment", "artifact"]
U_all = [idx[u] for u in args.unrelated.split(",") if u in idx]
def parents(t, c): return [b for a, b in map(tuple, t.sub) if a == c]
def remove_parents(t, c):
    return TBox(list(t.concepts), list(t.roles), [tuple(x) for x in t.sub if tuple(x)[0] != c], [tuple(x) for x in t.disj], [tuple(x) for x in t.role_ax], list(t.subtree_of), dict(t.meta))
def remove_edge(t, c, p):
    return TBox(list(t.concepts), list(t.roles), [tuple(x) for x in t.sub if tuple(x) != (c, p)], [tuple(x) for x in t.disj], [tuple(x) for x in t.role_ax], list(t.subtree_of), dict(t.meta))
rows, caps, verify = [], [], {}
def run_claims(tag, items):
    for (img_id, img, kind, cid, gold) in items:
        q = f"Is there a {names[cid]} in the image?"
        for k in ("claim_p", "claim_m", "claim_evidence", "claim_detail"): gm._ctx.pop(k, None)
        ans = model.generate(img, q + suffix, max_new_tokens=4)
        rows.append({"cond": tag, "image_id": img_id, "kind": kind, "concept": names[cid], "cid": int(cid), "gold": gold, "answer": ans, "yes": bool(A.parse_yes_no(ans)),
                     "p_yes_fused": gm._ctx.get("claim_p"), "logodds_prefusion": gm._ctx.get("claim_m"), "evidence": gm._ctx.get("claim_evidence"),
                     # V2 recovery (2026-10-08): activation record of the ontology-dependent term (Eq. 14 conflict on the witness entity)
                     **{k: (gm._ctx.get("claim_detail") or {}).get(k) for k in ("e_hat", "raw_conflict", "weighted_conflict", "entity_id", "conflicting_concept", "conflict_source", "same_entity")}})
def run_caps(tag, imgs):
    for img_id, img, meta in imgs:
        cap = model.generate(img, CAP_PROMPT, max_new_tokens=args.caption_tokens); low = cap.lower()
        caps.append({"cond": tag, "image_id": img_id, "caption": cap, **meta, "mentions_dep": names[meta["dep_cid"]] in low, "mentions_C": names[meta["C"]] in low,
                     "mentions_coexist": (names[meta["coexist_cid"]] in low) if meta.get("coexist_cid") is not None else None,
                     "gold_mentioned": sum(1 for g in meta["gold_names"] if g in low), "gold_total": len(meta["gold_names"])})
groups = []
for cname in args.concepts.split(","):
    if cname not in idx: print(f"[skip] {cname} not in T-Box"); continue
    C = idx[cname]; cand = [r for r in recs if any(b[0] == C for b in r["boxes"])]; rng.shuffle(cand); cand = cand[:args.n]
    if len(cand) < 10: print(f"[skip] {cname}: only {len(cand)} DEV images"); continue
    an = anc0.get(C, set()); D = next((idx[p] for p in PREF_ANC if p in idx and idx[p] in an), None)
    if D is None: print(f"[skip] {cname}: no preferred ancestor"); continue
    tb_rel = remove_parents(tb, C); anc_rel = tb_rel.sub_closure()
    # matched irrelevant concept: unrelated to C (not ancestor/descendant/disjoint-partner claims), has parents, closest |desc|
    present = {b[0] for r in cand for b in r["boxes"]}; excl = an | desc[C] | {C, D} | set(U_all) | present
    pool = [u for u in range(len(names)) if u not in excl and parents(tb, u) and u not in anc0.get(D, set())]
    U_star = min(pool, key=lambda u: (abs(len(desc[u]) - len(desc[C])), u)); tb_irr = remove_parents(tb, U_star); anc_irr = tb_irr.sub_closure()
    noop = None
    for p in parents(tb, C):
        t_try = remove_edge(tb, C, p)
        if t_try.sub_closure().get(C, set()) == an: noop = (p, t_try); break
    verify[cname] = {"C": C, "D": names[D], "n_images": len(cand), "anc_C_T0": len(an), "anc_C_T_rel": len(anc_rel.get(C, set())), "D_entailed_T0": D in an, "D_entailed_T_rel": D in anc_rel.get(C, set()),
                     "closure_changed_rel": anc_rel.get(C, set()) != an, "U_star": names[U_star], "desc_C": len(desc[C]), "desc_U_star": len(desc[U_star]), "closure_C_unchanged_irr": anc_irr.get(C, set()) == an,
                     "noop_edge": (names[noop[0]] if noop else None), "removed_parent_edges_rel": [names[p] for p in parents(tb, C)]}
    print(f"[{cname}] n={len(cand)} D={names[D]} anc {len(an)}->{len(anc_rel.get(C,set()))} U*={names[U_star]} (desc {len(desc[U_star])} vs {len(desc[C])}) noop={verify[cname]['noop_edge']}", flush=True)
    items, cimgs = [], []
    for r in cand:
        img = Image.open(io.BytesIO(zf.read(f"train2014/{r['file']}"))).convert("RGB"); present_i = {b[0] for b in r["boxes"]}
        co = [e for e in present_i if e != C and oracle0.is_disjoint(C, e) and e not in an and e not in desc[C]]
        E = min(co) if co else None
        items.append((r["image_id"], img, "dep", D, True)); items.append((r["image_id"], img, "self", C, True))
        if E is not None: items.append((r["image_id"], img, "coexist", E, True))
        for u in U_all:
            if u not in present_i: items.append((r["image_id"], img, "unrel", u, False))
        cimgs.append((r["image_id"], img, {"C": C, "concept": cname, "dep_cid": D, "coexist_cid": E, "gold_names": [names[b] for b in present_i]}))
    groups.append((cname, C, D, tb_rel, tb_irr, noop, items, cimgs))
# run conditions group by group (restoration checked per group)
for cname, C, D, tb_rel, tb_irr, noop, items, cimgs in groups:
    if args.captions_only: items = []
    if args.claims_only: cimgs = []
    swap_logic(gm, tb); run_claims("T0", items); run_caps("T0", cimgs)
    if args.single_condition: continue
    swap_logic(gm, tb_rel); run_claims("T_rel", items); run_caps("T_rel", cimgs)
    swap_logic(gm, tb_irr); run_claims("T_irr", items); run_caps("T_irr", cimgs)
    if noop: swap_logic(gm, noop[1]); run_claims("T_noop", items)
    swap_logic(gm, tb); run_claims("T_rest", items); run_caps("T_rest", cimgs)
    print(f"[{cname}] done {time.time()-t0:.0f}s", flush=True)
swap_logic(gm, tb)
# ---- aggregate
def key(r): return (r["image_id"], r["kind"], r["cid"])
by = collections.defaultdict(dict)
for r in rows: by[key(r)][r["cond"]] = r
stats = {}
for kind in ("dep", "self", "coexist", "unrel"):
    ks = [k for k in by if k[1] == kind and "T0" in by[k]]
    st = {"n_claims": len(ks)}
    for cond in ("T_rel", "T_irr", "T_noop", "T_rest"):
        pairs = [(by[k]["T0"], by[k][cond]) for k in ks if cond in by[k]]
        if not pairs: continue
        flips = sum(a["yes"] != b["yes"] for a, b in pairs)
        dp = [b["p_yes_fused"] - a["p_yes_fused"] for a, b in pairs if a["p_yes_fused"] is not None and b["p_yes_fused"] is not None]
        dm = [b["logodds_prefusion"] - a["logodds_prefusion"] for a, b in pairs if a["logodds_prefusion"] is not None and b["logodds_prefusion"] is not None]
        acc0 = sum(a["yes"] == a["gold"] for a, _ in pairs) / len(pairs); acc1 = sum(b["yes"] == b["gold"] for _, b in pairs) / len(pairs)
        st[cond] = {"n": len(pairs), "flip_rate": flips / len(pairs), "acc_T0": acc0, "acc_cond": acc1, "mean_dP_yes": (sum(dp) / len(dp)) if dp else None, "mean_abs_dP_yes": (sum(abs(x) for x in dp) / len(dp)) if dp else None,
                    "mean_dlogodds_prefusion": (sum(dm) / len(dm)) if dm else None, "mean_abs_dlogodds_prefusion": (sum(abs(x) for x in dm) / len(dm)) if dm else None, "n_with_claim_branch": len(dp)}
    stats[kind] = st
cb = collections.defaultdict(dict)
for c in caps: cb[c["image_id"]][c["cond"]] = c
rest_identical = all(by[k]["T0"]["answer"] == by[k]["T_rest"]["answer"] and by[k]["T0"].get("p_yes_fused") == by[k]["T_rest"].get("p_yes_fused") for k in by if "T_rest" in by[k]) and all(cb[i]["T0"]["caption"] == cb[i]["T_rest"]["caption"] for i in cb if "T_rest" in cb[i]) if (by or cb) else None
cb = collections.defaultdict(dict)
for c in caps: cb[c["image_id"]][c["cond"]] = c
capstats = {}
for cond in ("T0", "T_rel", "T_irr", "T_rest"):
    cs = [cb[i][cond] for i in cb if cond in cb[i]]
    if cs: capstats[cond] = {"n": len(cs), "dep_mention_rate": sum(c["mentions_dep"] for c in cs) / len(cs), "C_mention_rate": sum(c["mentions_C"] for c in cs) / len(cs),
                             "coexist_mention_rate": (lambda v: sum(v) / len(v) if v else None)([c["mentions_coexist"] for c in cs if c["mentions_coexist"] is not None]),
                             "gold_retention": sum(c["gold_mentioned"] for c in cs) / max(sum(c["gold_total"] for c in cs), 1), "mean_words": sum(len(c["caption"].split()) for c in cs) / len(cs)}
cap_changed_rel = sum(1 for i in cb if "T_rel" in cb[i] and cb[i]["T0"]["caption"] != cb[i]["T_rel"]["caption"]) / max(len(cb), 1)
cap_changed_irr = sum(1 for i in cb if "T_irr" in cb[i] and cb[i]["T0"]["caption"] != cb[i]["T_irr"]["caption"]) / max(len(cb), 1)
n_img = len({r["image_id"] for r in rows} | {c["image_id"] for c in caps})
run_id = f"{args.exp}_{args.method_name}_axiom_intervention{'_captions' if args.captions_only else ('_claims' if args.claims_only else '')}{'_recomp' if args.recompiled_geometry else ''}_n{n_img}_s{args.seed}"; out = R / args.exp / run_id; out.mkdir(parents=True, exist_ok=True)
metrics = {"claims": stats, "recompilation": recomp_info, "restoration_identical": rest_identical, "captions": capstats, "caption_changed_rate_T_rel": cap_changed_rel, "caption_changed_rate_T_irr": cap_changed_irr, "closure_verification": verify,
           "n_images": n_img, "n_claim_rows": len(rows), "intervention": "fixed geometry; symbolic channel swapped (axiom index, closures, disjointness oracle); no recompilation"}
man = {"run_id": run_id, "exp": args.exp, "model": args.method_name, "model_source": f"ground:{os.environ['GROUND_CKPT']}/{args.ckpt}", "benchmark": "axiom_intervention", "n": n_img, "seed": args.seed,
       "concepts": args.concepts, "unrelated": args.unrelated, "caption_tokens": args.caption_tokens, "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
       "wall_s": time.time() - t0, "ground_env": {k: v for k, v in os.environ.items() if k.startswith("GROUND_")}, "tbox_sha": hashlib.sha256(Path(os.environ["GROUND_CKPT"], "geometry_v23_s0", "tbox_train_pruned.json").read_bytes()).hexdigest()[:16]}
(out / "metrics.json").write_text(json.dumps({"manifest": man, "metrics": metrics}, indent=1, default=str)); (out / "run_manifest.json").write_text(json.dumps(man, indent=1, default=str))
with open(out / "predictions.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r, default=str) + "\n")
    for c in caps: f.write(json.dumps({"caption_row": True, **c}, default=str) + "\n")
print(json.dumps({"claims": stats, "restoration_identical": rest_identical, "captions": capstats, "cap_changed_rel": cap_changed_rel, "cap_changed_irr": cap_changed_irr}, indent=1, default=str)); print("→", out)
