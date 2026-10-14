"""Property tests for C3 (conformal risk control, answer-level bound, Venn–Abers) against simulation oracles."""
import random, sys, itertools
import numpy as np
sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V4"); sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V3/code")
from conformal.conformal import crc_thresholds, mondrian_thresholds, leaf_decision, answer_risk_bound, venn_abers, _isotonic_fit_predict

def synth(rng, n, prior=0.3, sep=1.5):
    y = (rng.random(n) < prior).astype(int); z = rng.normal(y * sep, 1.0); s = 1 / (1 + np.exp(-z)); return s, y

def false_det_rate(s, y, thr):
    d = np.array([leaf_decision(v, thr) for v in s]); return float(np.mean(((d == "T") & (y == 0)) | ((d == "F") & (y == 1))))

def test_crc_controls_false_determinate_risk_on_average():
    """Theorem C3.1 (marginal over calibration draws): mean test false-determinate rate <= alpha."""
    rng = np.random.default_rng(0)
    for alpha in (0.02, 0.05, 0.1):
        rates = []
        for _ in range(300):
            s, y = synth(rng, 400); st, yt = synth(rng, 2000); rates.append(false_det_rate(st, yt, crc_thresholds(s, y, alpha)))
        assert np.mean(rates) <= alpha + 0.005, (alpha, np.mean(rates))

def test_crc_infeasible_means_always_undetermined():
    s = np.array([0.1, 0.9, 0.5]); y = np.array([0, 1, 0])
    t_lo, t_hi = crc_thresholds(s, y, alpha=0.1)        # (0+1)/4 = 0.25 > 0.05 -> infeasible
    assert t_lo is None and t_hi is None and leaf_decision(0.99, (t_lo, t_hi)) == "U" and leaf_decision(0.0, (t_lo, t_hi)) == "U"

def test_thresholds_never_cross():
    rng = np.random.default_rng(1)
    for _ in range(200):
        s, y = synth(rng, 300, sep=rng.uniform(0, 3)); t_lo, t_hi = crc_thresholds(s, y, 0.2)
        if t_lo is not None and t_hi is not None: assert t_lo <= t_hi

def test_mondrian_per_group_control():
    rng = np.random.default_rng(2); alpha = 0.1; groups = ["a", "b"]
    rates = {g: [] for g in groups}
    for _ in range(200):
        cal = {g: synth(rng, 300, prior=p, sep=sp) for g, p, sp in (("a", 0.2, 2.0), ("b", 0.6, 0.8))}
        s = np.concatenate([cal[g][0] for g in groups]); y = np.concatenate([cal[g][1] for g in groups]); gr = np.concatenate([[g] * 300 for g in groups])
        thr = mondrian_thresholds(s, y, gr, alpha)
        for g, p, sp in (("a", 0.2, 2.0), ("b", 0.6, 0.8)):
            st, yt = synth(rng, 1500, prior=p, sep=sp); rates[g].append(false_det_rate(st, yt, thr[g]))
    for g in groups: assert np.mean(rates[g]) <= alpha + 0.01, (g, np.mean(rates[g]))

def test_answer_bound_holds_for_random_formulas():
    """Theorem C3.2: with per-leaf control at alpha, P(determinate answer wrong) <= |leaves(f)| * alpha (simulation over formulas)."""
    from ground_onto.decide import eval3
    from ground_onto.semantics import T, F, U
    rng = np.random.default_rng(3); prs = random.Random(3); alpha = 0.05; leaves = [f"c{i}" for i in range(5)]
    seps = {c: rng.uniform(0.5, 2.5) for c in leaves}; priors = {c: rng.uniform(0.1, 0.6) for c in leaves}
    thr = {c: crc_thresholds(*synth(rng, 600, priors[c], seps[c]), alpha) for c in leaves}
    def rf(depth):
        if depth == 0 or prs.random() < 0.3: return {"leaf": prs.choice(leaves)}
        r = prs.random()
        if r < 0.2: return {"not": rf(depth - 1)}
        return {("and" if r < 0.6 else "or"): [rf(depth - 1) for _ in range(prs.randint(2, 3))]}
    def lv(f, acc):
        k = next(iter(f))
        if k == "leaf": acc.add(f["leaf"])
        elif k == "not": lv(f["not"], acc)
        else: [lv(x, acc) for x in f[k]]
        return acc
    for _ in range(40):
        f = rf(3); L = lv(f, set()); wrong = det = 0
        for _ in range(1500):
            ytrue = {c: int(rng.random() < priors[c]) for c in leaves}
            s = {c: 1 / (1 + np.exp(-rng.normal(ytrue[c] * seps[c], 1.0))) for c in leaves}
            dec = {c: {"T": T, "F": F, "U": U}[leaf_decision(s[c], thr[c])] for c in leaves}
            v = eval3(f, dec, "exact")
            if v != U:
                det += 1; truth = eval3(f, {c: (T if ytrue[c] else F) for c in leaves}, "exact"); wrong += v != truth
        assert wrong / 1500 <= answer_risk_bound(len(L), alpha) + 0.02

def test_venn_abers_interval_and_isotonic_oracle():
    rng = np.random.default_rng(4); s, y = synth(rng, 300)
    for q in (0.05, 0.3, 0.5, 0.8, 0.97):
        p0, p1 = venn_abers(s, y, q); assert 0 <= p0 <= p1 <= 1
    # PAV oracle: compare with sklearn isotonic regression on random data
    from sklearn.isotonic import IsotonicRegression
    for _ in range(50):
        x = rng.random(80); yy = (rng.random(80) < x).astype(float); q = float(rng.random())
        ir = IsotonicRegression(out_of_bounds="clip").fit(x, yy)
        xs = np.sort(x); j = np.searchsorted(xs, q, side="right") - 1; ref = float(ir.predict([xs[max(j, 0)]])[0])
        assert abs(_isotonic_fit_predict(x, yy, q) - ref) < 1e-9

def test_venn_abers_calibration_in_simulation():
    """the realised positive rate among test points with a given interval lies (approximately) within the averaged interval."""
    rng = np.random.default_rng(5); s, y = synth(rng, 500); st, yt = synth(rng, 3000)
    iv = np.array([venn_abers(s, y, round(float(v), 3)) for v in st])
    for lo, hi in ((0.0, 0.2), (0.2, 0.5), (0.5, 1.0)):
        m = (iv.mean(1) >= lo) & (iv.mean(1) < hi)
        if m.sum() > 100: assert iv[m, 0].mean() - 0.05 <= yt[m].mean() <= iv[m, 1].mean() + 0.05
