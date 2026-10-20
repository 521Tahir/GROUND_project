"""The GROUND-ONTO V5 decision family and its DEV selection, shared by the confirmatory analysis and the post-hoc re-runs on earlier benchmarks.

Every member computes the exact supervaluation value over FREE external names; members differ in how calibrated leaf probabilities enter:
  crisp(tau)            leaf decisions at one threshold, exact supervaluation            (V1-like)
  band(lo, hi)          banded leaf decisions, exact supervaluation (+ U-policy when forced)  (V3)
  <agg>(a, b | t)       aggregation of probabilities (product = WMC, godel, twolevel, frank:L), thresholds on the lower/upper value
  hybrid_<agg>          band-determinate answers kept, the rest decided by <agg>
Selection: the DEV-accuracy maximiser; ties go to the earlier member in cfg["family_order"] (then alphabetical)."""
import numpy as np
from .decide import Agg, bounds, three_state, forced, leaves_of
from ground_onto.decide import eval3
from ground_onto.semantics import T, F, U
A3 = {T: "YES", F: "NO", U: "UNKNOWN"}

def agg_name(agg): return agg.kind if agg.kind != "frank" else f"frank:{agg.L:g}"
def family_rank(cfg, name):
    base = ("hybrid_" + name.split("_", 1)[1].split(":")[0]) if name.startswith("hybrid") else name.split(":")[0]
    return cfg["family_order"].index(base) if base in cfg["family_order"] else 99
def select_order(cfg, C):
    """members ordered by DEV accuracy; the deployed member is the earliest in cfg['family_order'] among those within cfg['select_tolerance_pts']
    (accuracy points, default 0) of the best DEV accuracy, which guards against selection noise among many near-equivalent members."""
    best = max(v[0] for v in C.values()); tol = cfg.get("select_tolerance_pts", 0.0) / 100.0
    close = [n for n in C if C[n][0] >= best - tol - 1e-12]; head = sorted(close, key=lambda n: (family_rank(cfg, n), n))
    rest = sorted([n for n in C if n not in close], key=lambda n: (-round(C[n][0], 12), family_rank(cfg, n), n))
    return head + rest
def quantile_grids(p, dev_imgs, leaves):
    allp = np.array([p(i, c) for i in dev_imgs for c in leaves]); lows = sorted(set(np.quantile(allp, np.linspace(0.80, 0.99, 25)).round(4)))
    grid = [(lo, hi) for lo in lows for hi in sorted({0.5, 0.6, 0.7, 0.8, 0.9, 0.95, round(1 - lo, 4)}) if hi > lo]
    return lows, grid

class Family:
    """p(i, c): calibrated probability; formulas: category -> compiled formula; leaves: vocabulary."""
    def __init__(self, cfg, p, formulas, leaves):
        self.cfg, self.p, self.F, self.leaves = cfg, p, formulas, leaves
        self.aggs = [Agg(k["kind"], k.get("L", 1.0)) for k in cfg["agg_candidates"]]
    def dec(self, i, lo, hi): return {c: (T if self.p(i, c) > hi else F if self.p(i, c) <= lo else U) for c in self.leaves}
    def band_answers(self, qs, lo, hi, forms=None):
        forms = forms or self.F
        return [("NO" if forms.get(q["category"]) is None else A3[eval3(forms[q["category"]], self.dec(q["image_id"], lo, hi), "exact")]) for q in qs]
    def agg_bounds(self, qs, agg, forms=None):
        forms = forms or self.F
        return [None if forms.get(q["category"]) is None else bounds(forms[q["category"]], {c: self.p(q["image_id"], c) for c in leaves_of(forms[q["category"]])}, agg) for q in qs]
    # ---------- three-state ----------
    def select_three(self, qd, dev_imgs):
        cfg = self.cfg; lows, grid = quantile_grids(self.p, dev_imgs, self.leaves); acc = lambda pred: float(np.mean([a == q["gold3"] for a, q in zip(pred, qd)]))
        def best_ab(Bd, keep=None):
            best = None
            for a in cfg["a_grid"]:
                for b in cfg["b_grid"]:
                    if b > a: continue
                    s = acc([three_state(x[0], x[1], a, b) if (keep is None or keep[k] == "UNKNOWN") else keep[k] for k, x in enumerate(Bd)])
                    if best is None or s > best[0] + 1e-12: best = (s, a, b)
            return best
        C = {}
        tc = max(lows + [0.5], key=lambda t: (acc(self.band_answers(qd, t, t)), -t)); C["crisp"] = (acc(self.band_answers(qd, tc, tc)), {"tau": tc}, lambda qs, forms=None, tc=tc: self.band_answers(qs, tc, tc, forms))
        bb = max(grid, key=lambda b_: (acc(self.band_answers(qd, *b_)), -b_[0])); C["band"] = (acc(self.band_answers(qd, *bb)), {"band": list(bb)}, lambda qs, forms=None, bb=bb: self.band_answers(qs, *bb, forms))
        vbd = self.band_answers(qd, *bb)
        for agg in self.aggs:
            Bd = self.agg_bounds(qd, agg); s, a, b = best_ab(Bd)
            C[agg_name(agg)] = (s, {"agg": agg.describe(), "a": a, "b": b}, lambda qs, forms=None, agg=agg, a=a, b=b: [("UNKNOWN" if x is None else three_state(x[0], x[1], a, b)) for x in self.agg_bounds(qs, agg, forms)])
            if agg.kind in ("product", "godel") or (agg.kind == "frank" and agg.L == 3.0):
                s2, a2, b2 = best_ab(Bd, keep=vbd)
                C["hybrid_" + agg_name(agg)] = (s2, {"band": list(bb), "agg": agg.describe(), "a": a2, "b": b2},
                    lambda qs, forms=None, agg=agg, a=a2, b=b2, bb=bb: [v if v != "UNKNOWN" else ("UNKNOWN" if x is None else three_state(x[0], x[1], a, b)) for v, x in zip(self.band_answers(qs, *bb, forms), self.agg_bounds(qs, agg, forms))])
        order = select_order(cfg, C); return C, order, lows, grid
    # ---------- forced yes/no ----------
    def select_forced(self, qd, dev_imgs):
        cfg = self.cfg; lows, grid = quantile_grids(self.p, dev_imgs, self.leaves)
        force = lambda a_, pol: np.array([(a == "YES") or (a == "UNKNOWN" and pol == "YES") for a in a_])
        facc = lambda pr: float(np.mean([bool(x) == q["gold"] for x, q in zip(pr, qd)]))
        def best_t(Bd, keep=None):
            best = None
            for t in cfg["t_grid"]:
                s = facc([(False if x is None else forced(x[0], x[1], t)) if (keep is None or keep[k] == "UNKNOWN") else (keep[k] == "YES") for k, x in enumerate(Bd)])
                if best is None or s > best[0] + 1e-12: best = (s, t)
            return best
        C = {}
        cb = max([(t, pol) for t in lows + [0.5] for pol in ("YES", "NO")], key=lambda x: (facc(force(self.band_answers(qd, x[0], x[0]), x[1])), -x[0]))
        C["crisp"] = (facc(force(self.band_answers(qd, cb[0], cb[0]), cb[1])), {"tau": cb[0], "u_policy": cb[1]}, lambda qs, forms=None, x=cb: force(self.band_answers(qs, x[0], x[0], forms), x[1]))
        bb = max([(lo, hi, pol) for lo, hi in grid for pol in ("YES", "NO")], key=lambda x: (facc(force(self.band_answers(qd, x[0], x[1]), x[2])), -x[0]))
        C["band"] = (facc(force(self.band_answers(qd, bb[0], bb[1]), bb[2])), {"band": [bb[0], bb[1]], "u_policy": bb[2]}, lambda qs, forms=None, x=bb: force(self.band_answers(qs, x[0], x[1], forms), x[2]))
        bbd = self.band_answers(qd, bb[0], bb[1])
        for agg in self.aggs:
            Bd = self.agg_bounds(qd, agg); s, t = best_t(Bd)
            C[agg_name(agg)] = (s, {"agg": agg.describe(), "t": t}, lambda qs, forms=None, agg=agg, t=t: np.array([False if x is None else forced(x[0], x[1], t) for x in self.agg_bounds(qs, agg, forms)]))
            if agg.kind in ("product", "godel") or (agg.kind == "frank" and agg.L == 3.0):
                s2, t2 = best_t(Bd, keep=bbd)
                C["hybrid_" + agg_name(agg)] = (s2, {"band": [bb[0], bb[1]], "agg": agg.describe(), "t": t2},
                    lambda qs, forms=None, agg=agg, t=t2, x=bb: np.array([(v == "YES") if v != "UNKNOWN" else (False if bnd is None else forced(bnd[0], bnd[1], t)) for v, bnd in zip(self.band_answers(qs, x[0], x[1], forms), self.agg_bounds(qs, agg, forms))]))
        order = select_order(cfg, C); return C, order, lows, grid

def metrics3(pred, qs):
    g = [q["gold3"] for q in qs]; n = len(g)
    def rec(c): s = [a == b for a, b in zip(pred, g) if b == c]; return 100 * float(np.mean(s)) if s else None
    det = [i for i, a in enumerate(pred) if a != "UNKNOWN"]
    return {"acc3": 100 * float(np.mean([a == b for a, b in zip(pred, g)])), "yes_recall": rec("YES"), "justified_no_recall": rec("NO"), "unknown_recall": rec("UNKNOWN"),
            "unjustified_no_pct": 100 * float(np.mean([a == "NO" and b != "NO" for a, b in zip(pred, g)])), "coverage": 100 * len(det) / n,
            "selective_acc": 100 * float(np.mean([pred[i] == g[i] for i in det])) if det else None}
