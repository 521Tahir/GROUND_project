"""E36 — activated held-out constraints (reviewer §5).

OCR-held ≈ 99% for every model because most generations never touch a held-out axiom. This
analysis keeps only the cases in which a held-out axiom is actually EXERCISED by a generation and
reports, per method (mean over seeds, from the saved captions of every method — no new
generation):

  disjointness  A ⊓ B ⊑ ⊥ ∈ T_held:  eligible = the caption mentions a concept ⊑* A or ⊑* B;
                 activated = an extracted same-entity or is-a assertion pairs an A-descendant with a
                 B-descendant → that assertion VIOLATES the held-out axiom (invisible to T_train);
  subsumption   C ⊑ D ∈ T_held:  activated = an is-a assertion "x is a y" with x ⊑* C;
                 correct if y is an ancestor of x (under T_train ∪ T_held), violating if
                 Disj*(y, D) — the typing contradicts the held-out parent; neutral otherwise;
  roles         C ⊑ ∃r.D:  the assertion extractor yields no role assertions → not evaluable
                 from text (reported as 0 activated, by construction).

Also reported: assertions / mentions per generation (coverage), the number of distinct held-out
axioms activated at least once per method, consistency CONDITIONAL on eligibility, and the plain
OCR-in / OCR-held of the same captions against the DEPLOYED ontology split (ontology_v23c), since
the Table-V OCR columns were scored against the earlier `data/ontology` (v21) split for every method.

Holdout boundary: the deployed model loads `geometry_v23_s0/tbox_train_pruned.json` only
(GroundEval → train_cfg["tbox"]); T_held is never read at inference — asserted by
tests/test_leakage.py::test_held_axioms_absent_from_deployed_tbox.
"""
import glob, hashlib, json, os, re, statistics, sys, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.ontology.store import TBox
from ground.eval.extractor import PhraseMatcher, _norm_words, _ISA_PATTERNS, ConsistencyChecker, ocr_ovc
from ground.eval.harness import git_state

R = Path(os.environ["GROUND_RESULTS"]); D = Path(os.environ["GROUND_DATA"]); C = Path(os.environ["GROUND_CKPT"])
TRAIN = C / "geometry_v23_s0" / "tbox_train_pruned.json"; HELD = D / "ontology_v23c" / "tbox_held.json"
t0 = time.time()
tr, he = TBox.load(TRAIN), TBox.load(HELD)
assert tr.concepts == he.concepts
N = len(tr.concepts)
# leak check (E34a, structural): no held axiom appears in the deployed T-Box
tr_sub, tr_disj, tr_role = set(map(tuple, tr.sub)), {tuple(sorted(x)) for x in tr.disj}, set(map(tuple, tr.role_ax))
leak = {"sub": sum(tuple(x) in tr_sub for x in he.sub), "disj": sum(tuple(sorted(x)) in tr_disj for x in he.disj),
        "role": sum(tuple(x) in tr_role for x in he.role_ax)}
print("held axioms literally present in deployed T_train:", leak)

# closures under T_train ∪ T_held (true facts) and under T_train alone
def closure(edges):
    par = defaultdict(set)
    for c, d in edges:
        par[c].add(d)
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
up_full = closure(list(map(tuple, tr.sub)) + list(map(tuple, he.sub)))
up_train = closure(list(map(tuple, tr.sub)))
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

# E34(a): held-out axioms that are ENTAILED by T_train are not genuinely held out (transitive
# closure / inherited roles); they are excluded from the activation maps and counted here.
def _entailed_sub(c, d): return d in up_train.get(c, set())
def _entailed_disj(a, b): return disj_star(a, b, P_train, up_train)
held_sub = [(j, (c, d)) for j, (c, d) in enumerate(he.sub) if not _entailed_sub(c, d)]
held_disj = [(i, (a, b)) for i, (a, b) in enumerate(he.disj) if not _entailed_disj(a, b)]
n_entailed = {"sub": len(he.sub) - len(held_sub), "disj": len(he.disj) - len(held_disj)}
print("held axioms entailed by T_train (excluded):", n_entailed, flush=True)
# held-axiom activation maps
side = defaultdict(list)          # concept -> [(axiom i, side)]
for i, (a, b) in held_disj:
    for x in down_full[a] | {a}: side[x].append((i, 0))
    for x in down_full[b] | {b}: side[x].append((i, 1))
subj = defaultdict(list)          # concept -> [axiom j] for held C ⊑ D with concept ⊑* C
for j, (c, d) in held_sub:
    for x in down_full[c] | {c}: subj[x].append(j)
matcher = PhraseMatcher(tr.concepts)
names = tr.concepts
from ground.modules.evidence import physical_mask
from ground.modules.router import MENTION_STOPLIST
OK = physical_mask(tr, stoplist=MENTION_STOPLIST, claimable_roots=False)   # strict extractor (HARNESS_CHANGELOG 2026-09-30)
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
                    if len(ss) == 2:                        # x and y on opposite sides → violation
                        act_d_pairs += 1; viol_d_pairs += 1; vd += 1; axioms_d.add(i)
        for x, y in isa:
            for j in subj.get(x, []):
                c, d = he.sub[j]; act_s += 1; axioms_s.add(j)
                if y in up_full[x]: ok_s += 1
                elif disj_star(y, d, P_full, up_full) and not disj_star(x, y, P_train, up_train):
                    viol_s += 1; vs += 1
        viol_d_gens += vd > 0; viol_s_gens += vs > 0
    o_in, o_held = ocr_ovc(caps, chk_in), ocr_ovc(caps, chk_held)
    return {"n": n, "mentions_per_gen": n_ment / n, "assertions_per_gen": n_assert / n,
            "disj_eligible_frac": elig_d / n, "disj_activated_pairs": act_d_pairs, "disj_violations": viol_d_pairs,
            "disj_violating_gens": viol_d_gens, "disj_consistency_given_eligible": 1 - viol_d_gens / max(elig_d, 1),
            "disj_assertion_opportunities": opp_d, "disj_violation_rate_per_opportunity": viol_d_pairs / max(opp_d, 1),
            "disj_axioms_activated": len(axioms_d), "sub_eligible_frac": elig_s / n, "sub_activated_isa": act_s,
            "sub_correct_isa": ok_s, "sub_violations": viol_s, "sub_violating_gens": viol_s_gens,
            "sub_consistency_given_eligible": 1 - viol_s_gens / max(elig_s, 1), "sub_axioms_activated": len(axioms_s),
            "role_activated": 0, "ocr_in_v23c": o_in["ocr"], "ovc_in_v23c": o_in["ovc"],
            "ocr_held_v23c": o_held["ocr"], "ovc_held_v23c": o_held["ovc"],
            "n_held_axioms": {"sub": len(he.sub), "disj": len(he.disj), "role": len(he.role_ax)}, "n_held_entailed_by_train_excluded": n_entailed}

runs = sorted(glob.glob(str(R / "E*" / "*_captions_n500_s*" / "predictions.jsonl")))
by_method = defaultdict(dict); rows = []
for p in runs:
    p = Path(p)
    if any(t in str(p) for t in ("_superseded", "SMOKE", "DIAG", "_dev")) or not (p.parent / "metrics.json").exists(): continue
    man = json.load(open(p.parent / "metrics.json"))["manifest"]; method, seed = man["model"], man["seed"]
    if seed in by_method[method]: continue
    caps = [json.loads(l).get("caption", "") for l in open(p)]
    m = analyse(caps); m["source_run"] = p.parent.name
    out = R / "E36" / f"E36_{method}_heldact_n{m['n']}_s{seed}"; out.mkdir(parents=True, exist_ok=True)
    manifest = {"run_id": out.name, "exp": "E36", "model": method, "benchmark": "heldact", "n": m["n"], "seed": seed,
                "source_run": p.parent.name, "tbox_train": str(TRAIN), "tbox_held": str(HELD), "held_leak_check": leak, "held_entailed_excluded": n_entailed,
                "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat()}
    blob = json.dumps({"manifest": manifest, "metrics": m}, indent=1)
    (out / "metrics.json").write_text(blob); (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / "metrics.sha").write_text(hashlib.sha256(blob.encode()).hexdigest()[:16])
    by_method[method][seed] = m
keys = ["disj_eligible_frac", "disj_assertion_opportunities", "disj_violations", "disj_violation_rate_per_opportunity", "disj_consistency_given_eligible", "disj_axioms_activated",
        "sub_eligible_frac", "sub_activated_isa", "sub_correct_isa", "sub_violations", "sub_consistency_given_eligible",
        "assertions_per_gen", "mentions_per_gen", "ocr_in_v23c", "ocr_held_v23c"]
lines = [f"E36 activated held-out constraints (captions n=500; mean±std over seeds; T_held v23c: {len(he.sub)} ⊑ / {len(he.disj)} ⊥ / {len(he.role_ax)} roles, of which entailed by T_train and excluded: {n_entailed}; roles: 0 activated by construction)", ""]
hdr = f"{'method':34s}" + "".join(f"{k[:18]:>20s}" for k in keys); lines.append(hdr)
for method in sorted(by_method):
    ms = list(by_method[method].values()); row = f"{method:34s}"
    for k in keys:
        v = [x[k] for x in ms]; mu = statistics.mean(v); sd = statistics.pstdev(v) if len(v) > 1 else 0
        row += f"{mu:>14.3f}±{sd:<4.2f}({len(v)})" if isinstance(mu, float) else f"{mu:>20}"
    lines.append(row)
Path("reports/stats/e36").mkdir(parents=True, exist_ok=True)
Path("reports/stats/e36/summary.txt").write_text("\n".join(lines)); print("\n".join(lines)); print(f"{time.time()-t0:.0f}s")
