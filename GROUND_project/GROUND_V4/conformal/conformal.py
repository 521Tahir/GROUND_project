"""C3 — Conformal risk-certified leaf decisions and answer-level risk bounds.

Leaf decisions. For a leaf instance (image, leaf c) with calibrated score s in [0,1] and label y in {0,1}, the decision is
    T if s > t_hi(c),  F if s <= t_lo(c),  U otherwise.
A *false-determinate* decision is (y=0 and T) or (y=1 and F). Thresholds are chosen on a calibration split by conformal risk control
(Angelopoulos et al., 2024): with the risk split as alpha/2 for false-T and alpha/2 for false-F,
    t_hi = min{ t : (n * Rhat_T(t) + 1) / (n + 1) <= alpha/2 },   Rhat_T(t) = mean 1[y=0, s>t]   (non-increasing in t)
    t_lo = max{ t : (n * Rhat_F(t) + 1) / (n + 1) <= alpha/2 },   Rhat_F(t) = mean 1[y=1, s<=t]  (non-decreasing in t)
Guarantee (Theorem C3.1): if calibration and test instances of leaf c are exchangeable, P(false-determinate decision on a test instance
of c) <= alpha (Mondrian / per-leaf version; the pooled version bounds the risk of a random leaf instance). If no threshold satisfies
the inequality (too few calibration instances), the leaf is never determinate (always U), which is conservative.

Answer-level bound (Theorem C3.2). If f's value is determinate (T/F) under the leaf decisions and the true value differs, then some
determinate leaf decision of f is false-determinate. Hence, with per-leaf control at level alpha,
    P(certified determinate answer is wrong) <= sum_{c in leaves(f)} alpha_c = |leaves(f)| * alpha.
The bound uses the formula's observable leaves, not the (data-dependent) witness: a union bound over a randomly selected witness is not
valid in general. Under independence of the leaf decision errors a tighter bound is 1 - prod_c (1 - alpha_c).

Venn–Abers (inductive) predictors give calibrated probability intervals [p0, p1] for a test score s from the calibration set; they are
the leaf intervals of the credal tier (C1)."""
import bisect
import numpy as np

def crc_thresholds(scores, labels, alpha):
    """pooled conformal risk control thresholds (t_lo, t_hi) or None components when infeasible."""
    s = np.asarray(scores, float); y = np.asarray(labels, int); n = len(s)
    cand = np.unique(np.concatenate([s, [0.0, 1.0]]))
    neg = np.sort(s[y == 0]); pos = np.sort(s[y == 1])
    # false-T count for threshold t: #neg with s > t ; false-F count: #pos with s <= t
    fT = lambda t: len(neg) - bisect.bisect_right(neg, t)
    fF = lambda t: bisect.bisect_right(pos, t)
    ok_hi = [t for t in cand if (fT(t) + 1) / (n + 1) <= alpha / 2]
    ok_lo = [t for t in cand if (fF(t) + 1) / (n + 1) <= alpha / 2]
    t_hi = min(ok_hi) if ok_hi else None
    t_lo = max(ok_lo) if ok_lo else None
    if t_hi is not None and t_lo is not None and t_lo > t_hi: t_lo = t_hi       # never both T and F
    return t_lo, t_hi

def mondrian_thresholds(scores, labels, groups, alpha):
    """per-group (per-leaf) CRC thresholds: {group: (t_lo, t_hi)}."""
    out = {}
    s = np.asarray(scores, float); y = np.asarray(labels, int); g = np.asarray(groups)
    for c in np.unique(g):
        m = g == c; out[c] = crc_thresholds(s[m], y[m], alpha)
    return out

def leaf_decision(s, thr):
    t_lo, t_hi = thr
    if t_hi is not None and s > t_hi: return "T"
    if t_lo is not None and s <= t_lo: return "F"
    return "U"

def answer_risk_bound(n_leaves, alpha, independent=False):
    """upper bound on P(certified determinate answer wrong) for a formula with n_leaves observable leaves under per-leaf control."""
    if independent: return 1.0 - (1.0 - alpha) ** n_leaves
    return min(1.0, n_leaves * alpha)

# ---------------- inductive Venn–Abers ----------------
def _isotonic_fit_predict(x, y, xq):
    """isotonic (non-decreasing) regression of y on x via pool-adjacent-violators; value at xq (right-continuous step)."""
    o = np.argsort(x, kind="mergesort"); xs = np.asarray(x)[o]; ys = np.asarray(y, float)[o]
    # PAV on blocks of tied x first
    ux, inv = np.unique(xs, return_inverse=True); sums = np.bincount(inv, weights=ys); cnts = np.bincount(inv)
    fit = _pav(sums / cnts, cnts.astype(float))
    j = np.searchsorted(ux, xq, side="right") - 1
    return float(fit[max(j, 0)])

def _pav(vals, w):
    """weighted pool-adjacent-violators on tie-pooled block means (compiled implementation when available; identical result)."""
    try:
        from sklearn.isotonic import isotonic_regression
        return np.asarray(isotonic_regression(vals, sample_weight=w, increasing=True), float)
    except ImportError:
        vals = list(vals); w = list(w); xb = [[i] for i in range(len(vals))]; n = len(vals); i = 0
        while i < len(vals) - 1:
            if vals[i] > vals[i + 1]:
                vals[i] = (vals[i] * w[i] + vals[i + 1] * w[i + 1]) / (w[i] + w[i + 1]); w[i] += w[i + 1]; xb[i] += xb[i + 1]
                del vals[i + 1], w[i + 1], xb[i + 1]
                if i > 0: i -= 1
            else: i += 1
        fit = np.empty(n)
        for v, idx in zip(vals, xb): fit[idx] = v
        return fit

def venn_abers(cal_scores, cal_labels, s):
    """[p0, p1]: isotonic calibration of the calibration set augmented with (s, 0) and with (s, 1), evaluated at s (Vovk & Petej 2014)."""
    x = np.append(np.asarray(cal_scores, float), s)
    p0 = _isotonic_fit_predict(x, np.append(np.asarray(cal_labels, float), 0.0), s)
    p1 = _isotonic_fit_predict(x, np.append(np.asarray(cal_labels, float), 1.0), s)
    return min(p0, p1), max(p0, p1)

_VA_CACHE = {}
def venn_abers_table(cal_scores, cal_labels, test_scores, decimals=4):
    """vectorised convenience: cache intervals per rounded test score (persistent across calls, keyed by the calibration set's content)."""
    cs = np.asarray(cal_scores, float); cl = np.asarray(cal_labels, float)
    ck = (len(cs), hash(cs.tobytes()), hash(cl.tobytes()), decimals); cache = _VA_CACHE.setdefault(ck, {}); out = []
    for s in test_scores:
        k = round(float(s), decimals)
        if k not in cache: cache[k] = venn_abers(cal_scores, cal_labels, k)
        out.append(cache[k])
    return out
