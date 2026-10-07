"""E36b — activated held-out constraint rescoring for caption runs that have NO E36 record yet
(deployed v4.2.7 config-B captions `ground_gx23c8` from E54 and other post-2026-10-02 caption runs).
Same procedure and T-Box files as scripts/analysis/e36_activated_heldout.py (logic copied verbatim);
writes NEW result dirs $GROUND_RESULTS/E36b/E36b_<method>_heldact_n500_s<seed> (R2: never rewrites E36).
CPU only; no new generation.
"""
import glob, hashlib, json, os, sys, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.ontology.store import TBox
from ground.eval.extractor import PhraseMatcher, _norm_words, _ISA_PATTERNS, ConsistencyChecker, ocr_ovc
from ground.eval.harness import git_state
R = Path(os.environ["GROUND_RESULTS"]); D = Path(os.environ["GROUND_DATA"]); C = Path(os.environ["GROUND_CKPT"])
TRAIN = C / "geometry_v23_s0" / "tbox_train_pruned.json"; HELD = D / "ontology_v23c" / "tbox_held.json"
ONLY = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else None
t0 = time.time(); tr, he = TBox.load(TRAIN), TBox.load(HELD); assert tr.concepts == he.concepts; N = len(tr.concepts)
tr_sub, tr_disj, tr_role = set(map(tuple, tr.sub)), {tuple(sorted(x)) for x in tr.disj}, set(map(tuple, tr.role_ax))
leak = {"sub": sum(tuple(x) in tr_sub for x in he.sub), "disj": sum(tuple(sorted(x)) in tr_disj for x in he.disj), "role": sum(tuple(x) in tr_role for x in he.role_ax)}
def closure(edges):
    par = defaultdict(set)
    for c, d in edges: par[c].add(d)
    up = {}
    def rec(c, guard):
        if c in up: return up[c]
        guard.add(c); out = set()
        for p in par.get(c, ()):
            if p in guard: continue
            out.add(p); out |= rec(p, guard)
        guard.discard(c); up[c] = out; return out
    for c in range(N): rec(c, set())
    return up
up_full = closure(list(map(tuple, tr.sub)) + list(map(tuple, he.sub))); up_train = closure(list(map(tuple, tr.sub)))
down_full = defaultdict(set)
for c, ups in up_full.items():
    for d in ups: down_full[d].add(c)
def partners(disj):
    p = defaultdict(set)
    for a, b in disj: p[a].add(b); p[b].add(a)
    return p
P_full = partners([tuple(x) for x in tr.disj] + [tuple(x) for x in he.disj]); P_train = partners([tuple(x) for x in tr.disj])
def disj_star(x, y, P, up):
    ux = up[x] | {x}; uy = up[y] | {y}
    return any(P.get(a, set()) & uy for a in ux)
held_sub = [(j, (c, d)) for j, (c, d) in enumerate(he.sub) if d not in up_train.get(c, set())]
held_disj = [(i, (a, b)) for i, (a, b) in enumerate(he.disj) if not disj_star(a, b, P_train, up_train)]
n_entailed = {"sub": len(he.sub) - len(held_sub), "disj": len(he.disj) - len(held_disj)}
side = defaultdict(list)
for i, (a, b) in held_disj:
    for x in down_full[a] | {a}: side[x].append((i, 0))
    for x in down_full[b] | {b}: side[x].append((i, 1))
subj = defaultdict(list)
for j, (c, d) in held_sub:
    for x in down_full[c] | {c}: subj[x].append(j)
matcher = PhraseMatcher(tr.concepts)
from ground.modules.evidence import physical_mask
from ground.modules.router import MENTION_STOPLIST
OK = physical_mask(tr, stoplist=MENTION_STOPLIST, claimable_roots=False)
chk_in, chk_held = ConsistencyChecker(tr, strict=True), ConsistencyChecker(he, strict=True)
def extract(text):
    words = _norm_words(text); hits = [h for h in matcher.find(words) if bool(OK[h[2]])]
    mentions = {h[2] for h in hits}
    same = [(c1, c2) for (s1, e1, c1), (s2, e2, c2) in zip(hits, hits[1:]) if s2 == e1 and c1 != c2]
    isa = []
    for pat in _ISA_PATTERNS:
        for m in pat.finditer(text.lower() + "."):
            xs = matcher.find(_norm_words(m.group(1))); ys = matcher.find(_norm_words(m.group(2)))
            if xs and ys and xs[-1][2] != ys[-1][2] and bool(OK[xs[-1][2]]) and bool(OK[ys[-1][2]]): isa.append((xs[-1][2], ys[-1][2]))
    return mentions, same, isa
def analyse(caps):
    n = len(caps); elig_d = elig_s = 0; viol_d_gens = viol_s_gens = 0
    act_d_pairs = viol_d_pairs = 0; act_s = ok_s = viol_s = 0; opp_d = 0
    axioms_d, axioms_s = set(), set(); n_ment = n_assert = 0
    for t in caps:
        mentions, same, isa = extract(t); n_ment += len(mentions); n_assert += len(same) + len(isa)
        ed = any(side.get(x) for x in mentions); es = any(subj.get(x) for x in mentions)
        elig_d += ed; elig_s += es; vd = vs = 0
        opp_d += sum(1 for x, y in same + isa if side.get(x) or side.get(y))
        for x, y in same + isa:
            sx, sy = side.get(x, []), side.get(y, [])
            if sx and sy:
                ax = {i for i, s in sx} & {i for i, s in sy}
                for i in ax:
                    ss = {s for k, s in sx if k == i} | {s for k, s in sy if k == i}
                    if len(ss) == 2: act_d_pairs += 1; viol_d_pairs += 1; vd += 1; axioms_d.add(i)
        for x, y in isa:
            for j in subj.get(x, []):
                c, d = he.sub[j]; act_s += 1; axioms_s.add(j)
                if y in up_full[x]: ok_s += 1
                elif disj_star(y, d, P_full, up_full) and not disj_star(x, y, P_train, up_train): viol_s += 1; vs += 1
        viol_d_gens += vd > 0; viol_s_gens += vs > 0
    o_in, o_held = ocr_ovc(caps, chk_in), ocr_ovc(caps, chk_held)
    return {"n": n, "mentions_per_gen": n_ment / n, "assertions_per_gen": n_assert / n, "disj_eligible_frac": elig_d / n, "disj_activated_pairs": act_d_pairs,
            "disj_violations": viol_d_pairs, "disj_violating_gens": viol_d_gens, "disj_consistency_given_eligible": 1 - viol_d_gens / max(elig_d, 1),
            "disj_assertion_opportunities": opp_d, "disj_violation_rate_per_opportunity": viol_d_pairs / max(opp_d, 1), "disj_axioms_activated": len(axioms_d),
            "sub_eligible_frac": elig_s / n, "sub_activated_isa": act_s, "sub_correct_isa": ok_s, "sub_violations": viol_s, "sub_violating_gens": viol_s_gens,
            "sub_consistency_given_eligible": 1 - viol_s_gens / max(elig_s, 1), "sub_axioms_activated": len(axioms_s), "role_activated": 0,
            "ocr_in_v23c": o_in["ocr"], "ovc_in_v23c": o_in["ovc"], "ocr_held_v23c": o_held["ocr"], "ovc_held_v23c": o_held["ovc"],
            "n_held_axioms": {"sub": len(he.sub), "disj": len(he.disj), "role": len(he.role_ax)}, "n_held_entailed_by_train_excluded": n_entailed}
have = set()
for f in glob.glob(str(R / "E36*" / "*" / "metrics.json")):
    mm = json.load(open(f))["manifest"]; have.add((mm["model"], mm["seed"]))
done = 0
for p in sorted(glob.glob(str(R / "E*" / "*_captions_n500_s*" / "predictions.jsonl"))):
    p = Path(p)
    if any(t in str(p) for t in ("_superseded", "SMOKE", "DIAG", "_dev")) or not (p.parent / "metrics.json").exists(): continue
    man = json.load(open(p.parent / "metrics.json"))["manifest"]; method, seed = man["model"], man["seed"]
    if (method, seed) in have or (ONLY and method not in ONLY): continue
    caps = [json.loads(l).get("caption", "") for l in open(p)]; m = analyse(caps); m["source_run"] = p.parent.name
    out = R / "E36b" / f"E36b_{method}_heldact_n{m['n']}_s{seed}"; out.mkdir(parents=True, exist_ok=True)
    manifest = {"run_id": out.name, "exp": "E36b", "model": method, "benchmark": "heldact", "n": m["n"], "seed": seed, "source_run": p.parent.name, "tbox_train": str(TRAIN), "tbox_held": str(HELD),
                "held_leak_check": leak, "held_entailed_excluded": n_entailed, "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0}
    blob = json.dumps({"manifest": manifest, "metrics": m}, indent=1)
    (out / "metrics.json").write_text(blob); (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(blob.encode()).hexdigest()[:16])
    have.add((method, seed)); done += 1
    print(f"{out.name}: opp {m['disj_assertion_opportunities']} viol {m['disj_violations']} rate {100*m['disj_violation_rate_per_opportunity']:.3f}% cons|elig {100*m['disj_consistency_given_eligible']:.1f} ocr_in {100*m['ocr_in_v23c']:.1f}", flush=True)
print(f"done {done} new records in {time.time()-t0:.0f}s")
