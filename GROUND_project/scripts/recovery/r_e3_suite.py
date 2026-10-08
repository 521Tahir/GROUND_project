"""E3-fix — tiny state-restoration / activation diagnostic suite for the binary claim path (config A), before any full rerun.
Conditions per concept group (geometry, weights, images, prompts, decoding fixed; only the consumed logic is swapped with
scripts/diag/ais.swap_logic, which now also swaps the CRD's own oracle/closure copy):
  T0        deployed T-Box                                  T0rep    same object again (GPU / kernel repeat floor)
  T0reload  identical content reloaded from a separate file (object identity must not matter)
  T_noop    redundant parent edge removed (closure of C unchanged)   T_rel   all parent edges of C removed (closure changes)
  T_irr     matched irrelevant concept's parents removed              T_rest  original object restored
Claim kinds: dep (ancestor D, gold yes), self (C, gold yes), coexist (disjoint partner present, gold yes), conf (a concept
disjoint with C ONLY through C's ancestors, absent from the image, gold no -> conflict term should weaken under T_rel),
unrel (unrelated absent concept, gold no). Full precision: p_yes_fused, LM margin, fused log-odds, claim_detail fields."""
import argparse, collections, hashlib, importlib.util, json, math, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.recovery.common import *
import torch
from ground.ontology.store import TBox
from ground.ontology.disjoint import DisjointOracle
from ground.eval import answers as A
spec = importlib.util.spec_from_file_location("ais", CODE / "scripts" / "diag" / "ais.py"); ais = importlib.util.module_from_spec(spec); spec.loader.exec_module(ais)
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default="gx23_s0"); ap.add_argument("--concepts", default="zebra,giraffe,dog"); ap.add_argument("--n", type=int, default=14)
ap.add_argument("--unrelated", default="cup,clock"); ap.add_argument("--variant", default="suite_s0"); ap.add_argument("--exp", default="E3fix_suite"); a = ap.parse_args(); t0 = time.time()
rng = random.Random(0); model = load_ground(a.ckpt); gm = model.gm; tb0 = gm.tbox; names = tb0.concepts; idx = {n: i for i, n in enumerate(names)}
anc0 = tb0.sub_closure(); oracle0 = DisjointOracle(tb0); desc = collections.defaultdict(set)
for c, ups in anc0.items():
    for u in ups: desc[u].add(c)
G = DATA / "grounding_v23"; recs = [json.loads(l) for l in open(G / "coco_dev_regions.jsonl")]; pool = set(splits()["dev_pool"]); recs = [r for r in recs if r["image_id"] in pool]
imgs = DevImages(); suffix = " Answer the question using a single word or phrase."
PREF = ["animal", "vehicle", "food", "mammal", "conveyance", "craft", "dish", "nutriment", "artifact"]
def parents(t, c): return [b for x, b in map(tuple, t.sub) if x == c]
def mk(t, sub): return TBox(list(t.concepts), list(t.roles), sub, [tuple(x) for x in t.disj], [tuple(x) for x in t.role_ax], list(t.subtree_of), dict(t.meta))
def remove_parents(t, c): return mk(t, [tuple(x) for x in t.sub if tuple(x)[0] != c])
def remove_edge(t, c, p): return mk(t, [tuple(x) for x in t.sub if tuple(x) != (c, p)])
def state_hash(gm):
    t = gm.tbox; h = lambda xs: hashlib.sha256(json.dumps(sorted(map(list, xs))).encode()).hexdigest()[:12]
    crd = getattr(gm, "crd", None)
    return {"tbox_sub": h(t.sub), "tbox_disj": h(t.disj), "tbox_role": h(t.role_ax), "tbox_obj": id(t), "disj_oracle_obj": id(gm._disj_d), "anc_C_sizes": None,
            "crd_oracle_is_current": (crd is None) or (crd._oracle is gm._disj_d), "crd_cache_len": (len(crd._ref_cache) if crd is not None else None), "axiom_index_obj": id(gm.axiom_index)}
def lo(p): p = min(max(p, 1e-12), 1 - 1e-12); return math.log(p / (1 - p))
rows = []; hashes = {}
def run(tag, items, group):
    hashes[f"{group}:{tag}"] = state_hash(gm)
    for (img_id, kind, cid, gold) in items:
        for k in ("claim_p", "claim_m", "claim_evidence", "claim_detail"): gm._ctx.pop(k, None)
        torch.manual_seed(0); ans = model.generate(imgs(img_id), f"Is there a {names[cid]} in the image?" + suffix, max_new_tokens=4)
        cd = gm._ctx.get("claim_detail") or {}; p = gm._ctx.get("claim_p")
        rows.append({"group": group, "cond": tag, "image_id": img_id, "kind": kind, "concept": names[cid], "cid": int(cid), "gold": gold, "answer": ans, "yes": A.parse_yes_no(ans),
                     "p_yes_fused": p, "fused_logodds": (lo(p) if p is not None else None), "m_prefusion": gm._ctx.get("claim_m"), "evidence_score": gm._ctx.get("claim_evidence"),
                     "e_hat": cd.get("e_hat"), "raw_conflict": cd.get("raw_conflict"), "weighted_conflict": cd.get("weighted_conflict"), "entity_id": cd.get("entity_id"), "conflicting_concept": (names[cd["conflicting_concept"]] if cd.get("conflicting_concept") is not None else None),
                     "conflict_source": cd.get("conflict_source"), "same_entity": cd.get("same_entity"), "fusion_fired": p is not None, "conflict_active": bool((cd.get("raw_conflict") or 0) > 0)})
verify = {}
for cname in a.concepts.split(","):
    C = idx[cname]; cand = [r for r in recs if any(b[0] == C for b in r["boxes"])]; rng.shuffle(cand); cand = cand[:a.n]
    an = anc0.get(C, set()); D = next((idx[p] for p in PREF if p in idx and idx[p] in an), None)
    if D is None or len(cand) < 5: print("[skip]", cname); continue
    tb_rel = remove_parents(tb0, C); anc_rel = tb_rel.sub_closure(); oracle_rel = DisjointOracle(tb_rel)
    present = {b[0] for r in cand for b in r["boxes"]}; excl = an | desc[C] | {C, D} | present
    pool_u = [u for u in range(len(names)) if u not in excl and parents(tb0, u) and u not in anc0.get(D, set())]
    U = min(pool_u, key=lambda u: (abs(len(desc[u]) - len(desc[C])), u)); tb_irr = remove_parents(tb0, U)
    noop = None
    for p in parents(tb0, C):
        t_try = remove_edge(tb0, C, p)
        if t_try.sub_closure().get(C, set()) == an: noop = (p, t_try); break
    # conf concept: disjoint with C under T0 but NOT under T_rel (so the conflict goes through C's ancestors), and absent from all cand images
    confs = [x for x in range(len(names)) if x not in present and x not in an and x not in desc[C] and oracle0.is_disjoint(C, x) and not oracle_rel.is_disjoint(C, x) and names[x] in ("car", "bus", "truck", "boat", "airplane", "train", "bicycle", "motorcycle", "pizza", "sandwich", "cake", "chair", "couch", "bed", "laptop", "vehicle", "food")]
    X = confs[0] if confs else None
    verify[cname] = {"C": cname, "D": names[D], "U_irr": names[U], "noop_edge": names[noop[0]] if noop else None, "conf_concept": names[X] if X is not None else None, "anc_T0": len(an), "anc_T_rel": len(anc_rel.get(C, set())), "D_entailed_T_rel": D in anc_rel.get(C, set()), "n_images": len(cand)}
    print(f"[{cname}] n={len(cand)} D={names[D]} U*={names[U]} noop={verify[cname]['noop_edge']} conf={verify[cname]['conf_concept']}", flush=True)
    items = []
    for r in cand:
        pres = {b[0] for b in r["boxes"]}; co = sorted(e for e in pres if e != C and oracle0.is_disjoint(C, e) and e not in an and e not in desc[C])
        items += [(r["image_id"], "dep", D, True), (r["image_id"], "self", C, True)]
        if co: items.append((r["image_id"], "coexist", co[0], True))
        if X is not None: items.append((r["image_id"], "conf", X, False))
        for u in a.unrelated.split(","):
            if u in idx and idx[u] not in pres: items.append((r["image_id"], "unrel", idx[u], False))
    ais.swap_logic(gm, tb0); run("T0", items, cname); run("T0rep", items, cname)
    ais.swap_logic(gm, TBox.load(Path(os.environ["GROUND_CKPT"]) / "geometry_v23_s0" / "tbox_train_pruned.json")); run("T0reload", items, cname)
    if noop: ais.swap_logic(gm, noop[1]); run("T_noop", items, cname)
    ais.swap_logic(gm, tb_rel); run("T_rel", items, cname)
    ais.swap_logic(gm, tb_irr); run("T_irr", items, cname)
    ais.swap_logic(gm, tb0); run("T_rest", items, cname)
    print(f"[{cname}] done {time.time()-t0:.0f}s", flush=True)
ais.swap_logic(gm, tb0)
# ---- aggregate: per condition vs T0, by kind
by = {}
for r in rows: by.setdefault((r["group"], r["image_id"], r["kind"], r["cid"]), {})[r["cond"]] = r
stats = {}
for cond in ("T0rep", "T0reload", "T_noop", "T_rel", "T_irr", "T_rest"):
    for kind in ("dep", "self", "coexist", "conf", "unrel"):
        pr = [(v["T0"], v[cond]) for v in by.values() if cond in v and v["T0"]["kind"] == kind and v["T0"]["p_yes_fused"] is not None and v[cond]["p_yes_fused"] is not None]
        if not pr: continue
        d = [b["fused_logodds"] - a_["fused_logodds"] for a_, b in pr]; dm = [b["m_prefusion"] - a_["m_prefusion"] for a_, b in pr]
        stats[f"{cond}|{kind}"] = {"n": len(pr), "identical_answer": sum(a_["answer"] == b["answer"] for a_, b in pr), "identical_p": sum(a_["p_yes_fused"] == b["p_yes_fused"] for a_, b in pr), "flips": sum(a_["yes"] != b["yes"] for a_, b in pr),
            "mean_d_fused_logodds": sum(d) / len(d), "n_nonzero_d_fused": sum(abs(x) > 1e-9 for x in d), "max_abs_d_fused": max(abs(x) for x in d), "mean_d_prefusion_margin": sum(dm) / len(dm), "n_nonzero_d_prefusion": sum(abs(x) > 1e-9 for x in dm),
            "conflict_active_T0": sum(a_["conflict_active"] for a_, _ in pr), "conflict_active_cond": sum(b["conflict_active"] for _, b in pr), "acc_T0": sum(a_["yes"] == a_["gold"] for a_, _ in pr) / len(pr), "acc_cond": sum(b["yes"] == b["gold"] for _, b in pr) / len(pr)}
m = {"n_rows": len(rows), "n_claims": len(by), "stats": stats, "verify": verify, "state_hashes": hashes, "restoration_identical_T_rest_vs_T0": all(v["T0"]["p_yes_fused"] == v["T_rest"]["p_yes_fused"] and v["T0"]["answer"] == v["T_rest"]["answer"] for v in by.values() if "T_rest" in v),
     "repeat_identical_T0rep_vs_T0": all(v["T0"]["p_yes_fused"] == v["T0rep"]["p_yes_fused"] for v in by.values() if "T0rep" in v), "reload_identical": all(v["T0"]["p_yes_fused"] == v["T0reload"]["p_yes_fused"] for v in by.values() if "T0reload" in v), "wall_s": time.time() - t0, "DEV_ONLY": True}
print(json.dumps({k: m[k] for k in ("n_rows", "n_claims", "restoration_identical_T_rest_vs_T0", "repeat_identical_T0rep_vs_T0", "reload_identical", "verify")}, indent=1))
for k, v in stats.items(): print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})
write_result(a.exp, a.variant, m, extra={"ckpt": a.ckpt}, rows=rows, rows_name="claims.jsonl")
