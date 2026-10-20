"""V5 decision-rule study, part 2 (CPU, cached V3 evidence; post-hoc on inspected TEST, operating points on V3 DEV only).
Part 1 showed that no single rule dominates: a crisp leaf threshold wins on PartialMix (max-style aggregation is robust to the positively
dependent false positives of a concept's leaves) and weighted model counting wins on Bool-V3 (probabilistic integration handles negation).
Part 2 evaluates aggregation rules that span the two regimes, all with external names FREE (exact lower/upper value over their assignments)
and (a, b) decision thresholds selected on DEV over a fine grid:
  prod      product/noisy-OR aggregation = weighted model counting under independence (reference)
  godel     min/max aggregation = comonotone (perfectly positively dependent) leaves; V1's fuzzy rule generalised to three states
  frank:L   Frank t-norm family with parameter L (L->0: min/max, L=1: product, L->inf: Lukasiewicz); L selected on DEV
  twolevel  flat disjunctions of atoms (compiled object concepts) aggregated by max (comonotone within a concept), everything else by
            product (independent across concepts)
  hybrid    V3 band kept where determinate (certified), remaining UNKNOWN resolved by twolevel / prod
Repeated variables are handled by Shannon expansion (exact under independence; a consistent rule otherwise). Forced mode (Bool-V3): the
midpoint of the bounds is thresholded at t (DEV). Writes GROUND_V5/results/v5_rule_study2.json."""
import json, os, sys, collections, math, time, itertools
import numpy as np
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; V5 = "/home/tahirahmad/GROUND_project/GROUND_V5"; sys.path.insert(0, V3 + "/code")
from ground_onto.semantics import T, F, U
from ground_onto.decide import eval3, concept_formula
src = open(V3 + "/code/evaluation/v3_heldout.py").read(); G = {}
exec(src[:src.index("# ======================= HV3-1")], G)
p = G["p"]; LEAVES = G["LEAVES"]; qd, qt, bd, bt = G["qd"], G["qt"], G["bd"], G["bt"]; CPM, REF = G["CPM"], G["REF"]; metrics, pboot = G["metrics"], G["pboot"]
devimgs = G["devimgs"]; band_pm = tuple(G["best"]); blo, bhi, bpol = G["blo"], G["bhi"], G["bpol"]; DEC = G["DEC"]
gb = np.array([q["gold"] for q in bt]); imgs_pm = [q["image_id"] for q in qt]; cats_pm = [q["category"] for q in qt]; imgs_b = [q["image_id"] for q in bt]; cats_b = [q["category"] for q in bt]
PMf = {q["category"]: concept_formula(CPM, q["category"]) for q in qd + qt}
# ---------------- aggregation ----------------
def frank_and(a, b, L):
    if L <= 1e-9: return min(a, b)
    if abs(L - 1.0) < 1e-9: return a * b
    if L > 1e6: return max(0.0, a + b - 1.0)
    return math.log1p((L ** a - 1.0) * (L ** b - 1.0) / (L - 1.0)) / math.log(L)
def make_agg(kind, L=1.0):
    if kind == "prod": AND = lambda ps: math.prod(ps); OR = lambda ps: 1.0 - math.prod(1.0 - x for x in ps)
    elif kind == "godel": AND = min; OR = max
    elif kind == "frank":
        def AND(ps):
            out = 1.0
            for x in ps: out = frank_and(out, x, L)
            return out
        OR = lambda ps: 1.0 - AND([1.0 - x for x in ps])
    else: raise ValueError(kind)
    return AND, OR
def is_atom(f): return next(iter(f)) in ("leaf", "missing")
def var_of(f): k = next(iter(f)); return f["leaf"] if k == "leaf" else "?" + f["missing"]
def occ(f, acc):
    k = next(iter(f))
    if k in ("leaf", "missing"): acc[var_of(f)] += 1
    elif k == "not": occ(f["not"], acc)
    else: [occ(x, acc) for x in f[k]]
    return acc
def tree_val(f, pr, fix, AND, OR, twolevel):
    k = next(iter(f))
    if k in ("leaf", "missing"):
        v = var_of(f); return (1.0 if fix[v] else 0.0) if v in fix else pr[v]
    if k == "not": return 1.0 - tree_val(f["not"], pr, fix, AND, OR, twolevel)
    ps = [tree_val(x, pr, fix, AND, OR, twolevel) for x in f[k]]
    if k == "and": return AND(ps)
    if twolevel and all(is_atom(x) for x in f[k]): return max(ps)       # a compiled object concept: comonotone leaves
    return OR(ps)
def value(f, pr, fix, AND, OR, twolevel):
    rep = sorted(v for v, n in occ(f, collections.Counter()).items() if n > 1 and v not in fix)
    if not rep: return tree_val(f, pr, fix, AND, OR, twolevel)
    v = rep[0]; return pr[v] * value(f, pr, {**fix, v: True}, AND, OR, twolevel) + (1.0 - pr[v]) * value(f, pr, {**fix, v: False}, AND, OR, twolevel)
def bounds(f, pr, AND, OR, twolevel):
    """(P_min, P_max) over all assignments of the external names (free)."""
    ext = sorted(v for v in occ(f, collections.Counter()) if v.startswith("?"))
    vals = [value(f, pr, dict(zip(ext, bits)), AND, OR, twolevel) for bits in itertools.product((True, False), repeat=len(ext))]
    return min(vals), max(vals)
def all_bounds(qs, formula_of, kind, L=1.0, twolevel=False):
    AND, OR = make_agg(kind, L); out = []
    for q in qs:
        f = formula_of(q["category"]); pr = {v: p(q["image_id"], v) for v in occ(f, collections.Counter()) if not v.startswith("?")}
        out.append(bounds(f, pr, AND, OR, twolevel))
    return out
# ---------------- decisions ----------------
def three(b_, a, b): return "YES" if b_[0] > a else "NO" if b_[1] <= b else "UNKNOWN"
def acc3(pred, qs): return float(np.mean([a == q["gold3"] for a, q in zip(pred, qs)]))
AG = sorted(set([round(x, 4) for x in np.linspace(0.05, 0.99, 48)] + [0.5, 0.9, 0.95, 0.98, 0.99]))   # a from 0.05: the question distribution over-represents present members (prior shift), so the DEV-optimal a can be well below 1/2
BG = sorted(set([round(x, 4) for x in np.linspace(0.005, 0.6, 60)] + [0.02, 0.05, 0.1]))
def select_three(Bd):
    best = None
    for a in AG:
        for b in BG:
            if b > a: continue
            s = acc3([three(x, a, b) for x in Bd], qd)
            if best is None or s > best[0] + 1e-12: best = (s, a, b)
    return best[1], best[2]
TS = np.linspace(0.02, 0.98, 97)
def select_forced(Bd):
    return float(max(TS, key=lambda t: (float(np.mean([((x[0] + x[1]) / 2 > t) == q["gold"] for x, q in zip(Bd, bd)])), -t)))
ref_pm = np.array([a == q["gold3"] for a, q in zip([{T: "YES", F: "NO", U: "UNKNOWN"}[eval3(PMf[q["category"]], DEC(q["image_id"], *band_pm), "exact")] for q in qt], qt)], float)
vbd = [{T: "YES", F: "NO", U: "UNKNOWN"}[eval3(PMf[q["category"]], DEC(q["image_id"], *band_pm), "exact")] for q in qd]
vbt = [{T: "YES", F: "NO", U: "UNKNOWN"}[eval3(PMf[q["category"]], DEC(q["image_id"], *band_pm), "exact")] for q in qt]
force = lambda a_, pol: np.array([(a == "YES") or (a == "UNKNOWN" and pol == "YES") for a in a_])
ref_b = (force([{T: "YES", F: "NO", U: "UNKNOWN"}[eval3(REF[q["category"]], DEC(q["image_id"], blo, bhi), "exact")] for q in bt], bpol) == gb).astype(float)
bbd = [{T: "YES", F: "NO", U: "UNKNOWN"}[eval3(REF[q["category"]], DEC(q["image_id"], blo, bhi), "exact")] for q in bd]
bbt = [{T: "YES", F: "NO", U: "UNKNOWN"}[eval3(REF[q["category"]], DEC(q["image_id"], blo, bhi), "exact")] for q in bt]
OUT = {"note": "post-hoc on inspected V3 TEST; DEV-only operating points; A4h evidence (V3 calibrator)", "v3_band_pm_acc3": 100 * float(ref_pm.mean()), "v3_bool_acc": 100 * float(ref_b.mean())}
RULES = [("prod", dict(kind="prod")), ("godel", dict(kind="godel")), ("twolevel", dict(kind="prod", twolevel=True))] + [(f"frank:{L}", dict(kind="frank", L=L)) for L in (1e-3, 0.01, 0.1, 0.3, 3.0, 10.0, 100.0)]
t0 = time.time()
for name, kw in RULES:
    Bd = all_bounds(qd, PMf.__getitem__, **kw); Bt = all_bounds(qt, PMf.__getitem__, **kw); a, b = select_three(Bd); pred = [three(x, a, b) for x in Bt]
    r = {"op": [a, b], **metrics(pred, qt), "vs_v3": pboot(ref_pm - np.array([x == q["gold3"] for x, q in zip(pred, qt)], float), imgs_pm, cats_pm)}
    # hybrid: band-determinate answers kept, UNKNOWN resolved by this rule's three-state decision with (a,b) re-selected on DEV for the resolved part
    best = None
    for a2 in AG:
        for b2 in BG:
            if b2 > a2: continue
            s = acc3([v if v != "UNKNOWN" else three(x, a2, b2) for v, x in zip(vbd, Bd)], qd)
            if best is None or s > best[0] + 1e-12: best = (s, a2, b2)
    hp = [v if v != "UNKNOWN" else three(x, best[1], best[2]) for v, x in zip(vbt, Bt)]
    r["hybrid"] = {"op": [best[1], best[2]], **metrics(hp, qt), "vs_v3": pboot(ref_pm - np.array([x == q["gold3"] for x, q in zip(hp, qt)], float), imgs_pm, cats_pm)}
    OUT.setdefault("PartialMix", {})[name] = r
    # Bool-V3 forced
    Bd = all_bounds(bd, REF.__getitem__, **kw); Bt = all_bounds(bt, REF.__getitem__, **kw); t = select_forced(Bd); pr = np.array([(x[0] + x[1]) / 2 > t for x in Bt])
    rb = {"op": [t], "acc": 100 * float(np.mean(pr == gb)), "vs_v3": pboot(ref_b - (pr == gb).astype(float), imgs_b, cats_b)}
    th = float(max(TS, key=lambda t_: (float(np.mean([((v == "YES") if v != "UNKNOWN" else ((x[0] + x[1]) / 2 > t_)) == q["gold"] for v, x, q in zip(bbd, Bd, bd)])), -t_)))
    hb = np.array([(v == "YES") if v != "UNKNOWN" else ((x[0] + x[1]) / 2 > th) for v, x in zip(bbt, Bt)])
    rb["hybrid"] = {"op": [th], "acc": 100 * float(np.mean(hb == gb)), "vs_v3": pboot(ref_b - (hb == gb).astype(float), imgs_b, cats_b)}
    OUT.setdefault("Bool-V3", {})[name] = rb
    print(f"{name:12s} PM {r['acc3']:.2f} (hybrid {r['hybrid']['acc3']:.2f}) op {r['op']}  | Bool {rb['acc']:.2f} (hybrid {rb['hybrid']['acc']:.2f}) t {t:.2f}  {time.time() - t0:.0f}s", flush=True)
json.dump(OUT, open(V5 + "/results/v5_rule_study2.json", "w"), indent=1); print("wrote", V5 + "/results/v5_rule_study2.json")
