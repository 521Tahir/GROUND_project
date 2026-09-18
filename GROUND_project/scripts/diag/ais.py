"""E20 — Axiom-Intervention Sensitivity (AIS), ADR-005 / Suggestion.txt §11.

Counterfactual T-Box:  T' = T − {C ⊑ D} + {C ⊑ D'}   (e.g. zebra ⊑ animal → zebra ⊑ vehicle)
Everything else fixed: weights, compiled geometry, image, prompt, router.
Only the LOGIC that GROUND-X consumes changes — the axiom index (POES energy),
the ⊑*/⊥ closures (ABox lifting, S-CRD conflicts, claim scores, certificate)
and the declared-disjointness index (AGCA κ).

Over DEV images whose ABox contains an entity of C, ask three yes/no claims:
    dependent-old:  "Is there a D in the image?"    (should flip yes → no-ish)
    dependent-new:  "Is there a D' in the image?"   (should flip no → yes-ish)
    unrelated:      "Is there a U in the image?"    (must not change)
and report
    AIS = #changes on dependent claims / #changes on all claims,
    plus the per-type flip rates. A shuffled/random ontology or a model whose
ontology is not load-bearing gives AIS ≈ share of dependent claims (chance).

usage: python scripts/diag/ais.py <ckpt> --concept zebra --old animal --new vehicle
       [--unrelated cup,chair,clock] [--n 60] [--out $GROUND_RESULTS/E20/...]
"""
import argparse, io, json, os, sys, time, zipfile
from pathlib import Path

import torch

sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.models.ground_vlm import GroundEval
from ground.modules.omp import AxiomIndex
from ground.ontology.store import TBox


def edited_tbox(tb: TBox, c: int, old: int, new: int) -> TBox:
    """Rewire C's DIRECT parent edge(s) to `new`. `old` is the dependent
    ancestor the claims query (it need not be a direct parent: zebra ⊑ animal
    is inferred through equine ⊑ ... ⊑ animal)."""
    sub = [tuple(x) for x in tb.sub if tuple(x)[0] != c] + [(c, new)]
    return TBox(list(tb.concepts), list(tb.roles), sub, [tuple(x) for x in tb.disj],
                [tuple(x) for x in tb.role_ax], list(tb.subtree_of), dict(tb.meta))


def swap_logic(gm, tb: TBox):
    """Re-derive every logic-bearing structure from `tb` (geometry untouched)."""
    dev = next(gm.backbone.parameters()).device
    ax = tb.tensors()
    gm.axiom_index = AxiomIndex(ax, gm.manifold.n_concepts); gm.axiom_index.to(dev)
    if gm.omp is not None:
        gm.omp.index = gm.axiom_index
    gm.tbox = tb
    if getattr(gm, "_anc", None) is not None:
        gm._anc = tb.sub_closure()
        gm._disj_d = {}
        for a, b in tb.disj_closed():
            gm._disj_d.setdefault(a, set()).add(b); gm._disj_d.setdefault(b, set()).add(a)
    if getattr(gm, "agca", None) is not None:
        from ground.modules.agca import DisjointIndex
        gm.agca.disj = DisjointIndex.from_tbox(tb, dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--concept", required=True); ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--unrelated", default="cup,chair,clock,book")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    t0 = time.time()
    model = GroundEval(os.environ["GROUND_CKPT"] + "/" + args.ckpt, device=args.device)
    gm = model.gm; tb = gm.tbox; names = tb.concepts; idx = {n: i for i, n in enumerate(names)}
    C, D, Dn = idx[args.concept], idx[args.old], idx[args.new]
    U = [idx[u] for u in args.unrelated.split(",") if u in idx]
    anc = tb.sub_closure()
    assert D in anc.get(C, set()), f"{args.old} is not an ancestor of {args.concept}"
    assert Dn not in anc.get(C, set()), f"{args.new} already subsumes {args.concept}"
    parents = [names[b] for a, b in map(tuple, tb.sub) if a == C]
    print(f"[ais] direct parents of {args.concept}: {parents} → rewired to {args.new}", flush=True)
    data = Path(os.environ["GROUND_DATA"])
    cats = json.load(open(data / "grounding" / "categories.json"))
    cat_ids = [int(k) for k, v in cats.items() if v["cid"] == C]
    recs = [json.loads(l) for l in open(data / "grounding" / "coco_dev_regions.jsonl")]
    recs = [r for r in recs if any(b[0] == C for b in r["boxes"])][:args.n]
    assert recs, "no DEV image contains the concept"
    zf = zipfile.ZipFile(data / "coco" / "train2014.zip")
    from PIL import Image
    from ground.eval import answers as A
    claims = [("dep_old", D), ("dep_new", Dn)] + [("unrelated", u) for u in U]
    suffix = " Answer the question using a single word or phrase."

    def run(tag):
        out = {}
        for r in recs:
            img = Image.open(io.BytesIO(zf.read(f"train2014/{r['file']}"))).convert("RGB")
            for kind, cid in claims:
                q = f"Is there a {names[cid]} in the image?"
                ans = model.generate(img, q + suffix, max_new_tokens=4)
                out[(r["image_id"], kind, cid)] = bool(A.parse_yes_no(ans))
        return out

    base = run("T")
    swap_logic(gm, edited_tbox(tb, C, D, Dn))
    edit = run("T'")
    swap_logic(gm, tb)
    stats = {}
    for kind, _ in claims:
        keys = [k for k in base if k[1] == kind]
        ch = sum(base[k] != edit[k] for k in keys)
        stats[kind] = {"n": len(keys), "changed": ch, "rate": ch / max(len(keys), 1),
                       "yes_before": sum(base[k] for k in keys) / max(len(keys), 1),
                       "yes_after": sum(edit[k] for k in keys) / max(len(keys), 1)}
    dep = stats["dep_old"]["changed"] + stats["dep_new"]["changed"]
    allc = sum(v["changed"] for v in stats.values())
    ais = dep / max(allc, 1)
    res = {"ckpt": args.ckpt, "edit": f"{args.concept} ⊑ {args.old} → {args.concept} ⊑ {args.new}",
           "n_images": len(recs), "stats": stats, "ais": ais,
           "chance": 2 / len(claims), "wall_s": time.time() - t0}
    print(json.dumps(res, indent=1), flush=True)
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        json.dump(res, open(Path(args.out) / "ais.json", "w"), indent=1)


if __name__ == "__main__":
    main()
