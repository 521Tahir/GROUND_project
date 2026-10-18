"""Appendix / analysis tables of the V4 paper (paper_v4/generated/TA_*.tex), called at the end of v4_tables.py; every cell comes from a
program-written file. A missing input yields a table whose cells are \\TBD and a warning on stderr (never an invented value), so the paper
still builds. Standalone (same arguments as v4_tables.py; descriptive inputs are read next to the results file):
    python3 v4_tables_appendix.py [results.json] [out_dir]
Inputs: the confirmatory JSON (operating points, rho_hat, WMC margins), v4_posthoc.json (T1_ci, error_taxonomy), v4_cost.json, the benchmark
files <OV>/{dev,test}_*.jsonl (gold labels only), <OV>/ext_lvis_partialmix_h.json + hyponyms_v4.json (rho_hat counts), the translator outputs
<OV>/outputs/translate_*_cegtr.json (per-concept repair history), and DEV-only stored evidence for the count box threshold / residual quantiles
(recomputed with v4_confirmatory.fit_counts, which the confirmatory run uses but does not store)."""
import glob, json, os, sys
OVD = os.environ.get("OC_V4_DIR", "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/ontocontrol/v4")
BENCH = {"partialmix_h": "PartialMix-H", "partialmix_w": "PartialMix-W", "partialmix_lvis": "PartialMix-LVIS", "bool_v4": "Bool-V4", "count_v4": "Count-V4", "attr_v4": "Attr-V4"}
TRACE_K = 3   # fixed selection rule: the first TRACE_K concepts (sorted identifiers) with >= 1 repair round, per CEGTR translator file
TBD = "\\TBD"
def warn(*a): print("[v4_tables_appendix] WARNING:", *a, file=sys.stderr, flush=True)
def row(cells): return " & ".join(cells) + " \\\\"
def tab(spec, head, rows):
    return "\n".join([f"\\begin{{tabular}}{{{spec}}}", "\\toprule", row(head), "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"])
def tx(s):
    s = str(s)
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("_", "\\_"), ("$", "\\$"), ("{", "\\{"), ("}", "\\}"), ("~", "\\~{}"), ("^", "\\^{}")):
        s = s.replace(a, b)
    return s
def f1(x, sign=False): return TBD if x is None else (f"{x:+.1f}" if sign else f"{x:.1f}")
def fx(x, d=2): return TBD if x is None else f"{x:.{d}f}"
def pair(p, d=2): return TBD if not p or any(v is None for v in p) else f"({p[0]:.{d}f}, {p[1]:.{d}f})"
def tbd_table(spec, head, why, n=1):
    warn(why); return tab(spec, head, [row([TBD] * len(head)) for _ in range(n)])
def jl(p): return [json.loads(l) for l in open(p)]
def get(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d: return None
        d = d[k]
    return d
# ---------------- TA_error_taxonomy (v4_posthoc.json: error_taxonomy) ----------------
def ta_error_taxonomy(PH):
    head = ["Method", "Errors", "Transl.", "Percep.", "Determ.", "Interp.", "Other"]; spec = "lrrrrrr"
    T = get(PH, "error_taxonomy", "methods")
    if not T: return tbd_table(spec, head, "TA_error_taxonomy: no error_taxonomy in v4_posthoc.json (run v4_posthoc.py after v4_confirmatory.py)", 3)
    rows = []
    for meth in sorted(T, key=lambda m: (m != "GROUND-V4", T[m]["group"], m)):
        v = T[meth]; e = v["errors"]
        sh = lambda k: "--" if v.get(k) is None or e == 0 else f1(100 * v[k] / e)
        rows.append(row([("\\textbf{%s}" % meth) if meth == "GROUND-V4" else tx(meth), f"{e}/{v['n']}"] + [sh(k) for k in ("translation", "perception", "determinacy", "interpretation", "other")]))
    return tab(spec, head, rows)
# ---------------- TA_benchmark_states (gold labels of the benchmark files) ----------------
def ta_benchmark_states():
    head = ["Benchmark", "Gold", "Split", "$N$", "YES", "NO", "UNKNOWN"]; spec = "lllrrrr"; rows = []
    golds = {"partialmix_h": [("formal", "gold3")], "partialmix_w": [("world", "gold3_world"), ("world, strict", "gold3_world_strict"), ("formal", "gold3")],
             "partialmix_lvis": [("formal", "gold3")], "bool_v4": [("binary", "gold")], "count_v4": [("formal", "gold3")], "attr_v4": [("formal", "gold3")]}
    for b, gs in golds.items():
        first = True
        for lab, key in gs:
            for sp in ("dev", "test"):
                p = f"{OVD}/{sp}_{b}.jsonl"
                if not os.path.exists(p): warn(f"TA_benchmark_states: {p} missing"); rows.append(row([BENCH[b] if first else "", lab, sp.upper(), TBD, TBD, TBD, TBD])); first = False; continue
                Q = jl(p); n = len(Q)
                vals = [("YES" if q.get(key) else "NO") if key == "gold" else q.get(key) for q in Q]
                cell = lambda s: f"{sum(x == s for x in vals)} ({100 * sum(x == s for x in vals) / n:.1f})" if n else TBD
                if any(x not in ("YES", "NO", "UNKNOWN") for x in vals): warn(f"TA_benchmark_states: {b} {sp} {key} has values outside YES/NO/UNKNOWN")
                rows.append(row([BENCH[b] if first else "", lab, sp.upper(), str(n), cell("YES"), cell("NO"), "--" if key == "gold" else cell("UNKNOWN")])); first = False
        rows.append("\\midrule")
    rows.pop(); return tab(spec, ["Benchmark", "Gold", "Split", "$N$", "YES (\\%)", "NO (\\%)", "UNKNOWN (\\%)"], rows)
# ---------------- TA_operating_points (confirmatory JSON + DEV-only count fit) ----------------
def count_fit():
    """box threshold (CAL-FIT) and split-conformal residual quantiles (CAL-CONF), exactly v4_confirmatory.fit_counts (DEV images only)."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import v4_confirmatory as vc
        if not vc.E["owl_coco"]: warn("TA_operating_points: no stored OWLv2 COCO evidence; count fit TBD"); return None
        return vc.fit_counts()
    except Exception as ex:   # missing evidence / labels: the cells stay TBD
        warn(f"TA_operating_points: count fit failed ({type(ex).__name__}: {ex}); cells TBD"); return None
def ta_operating_points(R):
    head = ["Operating point (selected on CAL-CONF)", "Value"]
    if not R: return tbd_table("lr", head, "TA_operating_points: no confirmatory JSON", 6)
    wi = R.get("wmc_info") or {}; cf = count_fit(); miss = []
    def chk(v, lab):
        if v is None: miss.append(lab)
        return v
    ab_l = chk(get(R, "partialmix_lvis", "ab_selected"), "PartialMix-LVIS (a,b)")
    rows = [row(["PartialMix-H $(a,b)$, formal gold", pair(chk(R.get("ab_selected"), "PartialMix-H (a,b)"))]),
            row(["PartialMix-W $(a,b)$, $\\hat\\rho$, world gold", pair(chk(get(R, "ab_world", "rho_hat"), "PartialMix-W (a,b) rho_hat"))]),
            row(["PartialMix-W $(a,b)$, $\\rho=1$, world gold", pair(chk(get(R, "ab_world", "rho_one"), "PartialMix-W (a,b) rho=1"))]),
            row(["PartialMix-LVIS $(a,b)$", pair(ab_l)]),
            row(["Bool-V4 forcing threshold $t$", fx(chk(get(R, "bool_v4", "t"), "Bool-V4 t"))]),
            row(["Symmetric band $t$ (ablation)", fx(chk(get(R, "ablations", "v3_band", "band_t"), "v3_band t"))])]
    for b in ("partialmix_h", "partialmix_w"):
        d = wi.get(b) or {}
        rows.append(row([f"WMC margin $d$, {BENCH[b]} (coverage \\%)", (f"{d['d']:.3f} ({100 * d['coverage']:.1f})" if d.get("d") is not None and d.get("coverage") is not None else chk(None, f"WMC d {b}") or TBD)]))
    if cf is None: miss.append("count fit")
    t, qlo, qhi = cf if cf else (None, {}, {})
    rows += [row(["Count-V4 box score threshold", fx(t)]),
             row(["Count residual quantiles, $k=0$ (below / above)", f"{qlo[False]} / {qhi[False]}" if cf else TBD]),
             row(["Count residual quantiles, $k>0$ (below / above)", f"{qlo[True]} / {qhi[True]}" if cf else TBD])]
    if miss: warn("TA_operating_points: TBD cells for", ", ".join(miss))
    return tab("lr", head, rows)
# ---------------- TA_rho_hat (confirmatory JSON rho_hat; fallback: same estimator on DEV LVIS labels) ----------------
def ta_rho_hat(R):
    head = ["Open concept", "LVIS kinds $\\notin L\\cup H$", "Hyponyms $|H|$", "$\\hat\\rho_X$", "Wilson 95\\%"]
    pe, ph = f"{OVD}/ext_lvis_partialmix_h.json", f"{OVD}/hyponyms_v4.json"
    if not (os.path.exists(pe) and os.path.exists(ph)): return tbd_table("lrrrr", head, f"TA_rho_hat: {pe} or {ph} missing", 3)
    EXT, HY = json.load(open(pe)), json.load(open(ph)); RH = (R or {}).get("rho_hat")
    if not RH:
        warn("TA_rho_hat: no rho_hat in the confirmatory JSON; computing the same estimator (v4_confirmatory.rho_hat, DEV LVIS labels) here")
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import v4_confirmatory as vc
            RH = {c: {"rho": vc.rho_hat(c)[0], "wilson95": list(vc.rho_hat(c)[1])} for c in EXT}
        except Exception as ex: return tbd_table("lrrrr", head, f"TA_rho_hat: estimator failed ({type(ex).__name__}: {ex})", 3)
    norm = lambda s: s.lower().replace("_", " ").strip(); rows = []
    for c in sorted(EXT):
        hyp = {norm(h) for h in HY.get(c, [])}; beyond = [l for l in EXT[c] if norm(l) not in hyp]; v = RH.get(c)
        if v is None: rows.append(row([tx(c), str(len(beyond)), str(len(HY.get(c, []))), TBD, TBD])); warn(f"TA_rho_hat: no estimate for {c}"); continue
        if not EXT[c]: rows.append(row([tx(c), "0", str(len(HY.get(c, []))), f"{v['rho']:.3f}$^\\dagger$", "--"])); continue
        rows.append(row([tx(c), str(len(beyond)), str(len(HY.get(c, []))), f"{v['rho']:.3f}", f"[{v['wilson95'][0]:.3f}, {v['wilson95'][1]:.3f}]"]))
    rows.append("\\midrule"); rows.append("\\multicolumn{5}{l}{$^\\dagger$no LVIS class maps into the concept's taxonomy subtree (empty extension): $\\rho_X=1$ by convention, no interval} \\\\")
    return tab("lrrrr", head, rows)
# ---------------- TA_ci (v4_posthoc.json: T1_ci) ----------------
def ta_ci(PH):
    head = ["Benchmark", "Method", "Acc.", "95\\% CI", "GROUND$-$method", "95\\% CI"]; spec = "llrrrr"; CI = (PH or {}).get("T1_ci")
    if not CI: return tbd_table(spec, head, "TA_ci: no T1_ci in v4_posthoc.json", 3)
    rows = []
    for b in [b for b in BENCH if b in CI]:
        mm = CI[b]
        for k, meth in enumerate(sorted(mm, key=lambda m: (m != "GROUND-V4", m))):
            d = mm[meth]; g = d.get("ground_minus_method")
            rows.append(row([BENCH[b] if k == 0 else "", ("\\textbf{%s}" % meth) if meth == "GROUND-V4" else tx(meth), f1(d["acc"]), f"[{f1(d['ci95'][0])}, {f1(d['ci95'][1])}]",
                             f1(g["delta"], True) if g else "--", f"[{f1(g['ci95'][0], True)}, {f1(g['ci95'][1], True)}]" if g else "--"]))
        rows.append("\\midrule")
    if rows: rows.pop()
    return tab(spec, head, rows)
# ---------------- TA_cegtr_traces (translator outputs: per-concept repair history and final certificate) ----------------
def ta_cegtr_traces():
    head = ["Round", "Hard violations (D2/D3)", "Advisory (D1)", "Fed back"]; spec = "rp{2.5cm}p{2.3cm}p{2.5cm}"
    files = sorted(glob.glob(f"{OVD}/outputs/translate_*_cegtr.json"))
    if not files: return tbd_table(spec, head, f"TA_cegtr_traces: no {OVD}/outputs/translate_*_cegtr.json", 3)
    P = lambda s: "\\raggedright " + s; rowr = lambda cells: " & ".join(cells) + " \\tabularnewline"   # \raggedright redefines \\
    cond = lambda xs: ", ".join(f"{k} {tx(x)}" for k, x in xs) or "none"
    rows = []
    for p_ in files:
        tr = json.load(open(p_)); name = os.path.basename(p_)[len("translate_"):-5]
        sel = [k for k in sorted(tr) if len(tr[k].get("history") or []) > 1][:TRACE_K]
        for k in sel:
            v = tr[k]; H = v["history"]
            rows.append("\\multicolumn{4}{l}{\\textit{%s} (%s, %d repair round%s)} \\\\" % (tx(k), tx(name), len(H) - 1, "" if len(H) == 2 else "s"))
            for j, h in enumerate(H):
                if not h.get("parsed"): viol, adv, fb = "unparsed", "--", "parse request"
                else:
                    bad = [tuple(x) for x in h.get("violations") or []]; ad = list(h.get("advisory") or [])
                    viol, adv = cond(bad), ", ".join(tx(x) for x in ad) or "none"; fb = cond((bad + [("D1", x) for x in ad])[:3])
                if j == len(H) - 1: fb = "-- (stop)"
                rows.append(rowr([str(h.get("round", j)), P(viol), P(adv), P(fb)]))
            c = v.get("certificate")
            fin = ("no formula" if c is None else f"{len(c.get('satisfied') or [])} conditions satisfied; unsatisfied: {cond([tuple(x) for x in c.get('unsatisfied') or []])}; "
                   f"advisory: {', '.join(tx(x) for x in c.get('advisory') or []) or 'none'}")
            rows.append(rowr(["", "\\multicolumn{3}{p{7.6cm}}{" + P("Final certificate: " + fin) + "}"]))
            rows.append("\\midrule")
    if not rows: return tbd_table(spec, head, "TA_cegtr_traces: no concept with a repair round in the CEGTR outputs", 1)
    rows.pop(); return tab(spec, head, rows)
# ---------------- TA_cost_extended (v4_cost.json) ----------------
def ta_cost_extended(COST):
    head = ["Pipeline", "WL", "p50", "p95", "Mean", "Prefill", "Queries (\\#)", "Detect.", "Reason.", "Cert.\\ (ms)"]; spec = "llrrrrrrrr"
    if not COST: return tbd_table(spec, head, "TA_cost_extended: no v4_cost.json next to the results file", 3)
    S, B = COST["summary_seconds"], COST.get("breakdown_mean_s") or {}; rows = []
    lab = {"ground_full": "GROUND-V4", "ground_nodet": "w/o det.", "b1_cached": "B1 cached"}
    for p_ in ("ground_full", "ground_nodet", "b1_cached"):
        for k, wl in enumerate(("W1", "W2", "W3", "W4")):
            s = S[p_][wl]; b = (B.get(p_) or {}).get(wl) or {}; g = lambda key, d=2: f"{b[key]:.{d}f}" if key in b else "--"
            q = g("leaf_queries") if "leaf_queries" in b else g("questions"); nq = g("n_leaf_queries", 0) if "n_leaf_queries" in b else g("n_forwards", 0)
            cg = f"{1000 * b['cert_gen']:.1f}/{1000 * b['cert_verify']:.1f}" if "cert_gen" in b else "--"
            rows.append(row([lab[p_] if k == 0 else "", wl, f"{s['p50']:.2f}", f"{s['p95']:.2f}", f"{s['mean']:.2f}", g("prefill"), f"{q} ({nq})", g("detectors"), g("reasoning"), cg]))
        rows.append("\\midrule")
    fx_ = COST.get("fixed_costs_s") or {}
    names = {"import_and_load_stored_evidence_s": "import, load stored evidence", "calibration_fit_s": "calibration fits", "compile_s": "ontology compilation",
             "load_qwen7b_s": "load Qwen2.5-VL-7B", "load_owlv2_s": "load OWLv2-large", "load_gdino_s": "load Grounding-DINO"}
    rows.append("\\multicolumn{10}{l}{\\textit{One-off costs (s); Cert.\\ = certificate generation/verification}} \\\\")
    for k, v in fx_.items(): rows.append(row(["\\multicolumn{4}{l}{%s}" % tx(names.get(k, k)), f"{v:.2f}", "\\multicolumn{5}{l}{}"]))
    rows.append(row(["\\multicolumn{4}{l}{peak GPU memory (GB)}", f"{COST['peak_gpu_mem_gb']:.1f}", "\\multicolumn{5}{l}{%d images, %s}" % (COST["images"], tx(COST.get("gpu", "")))]))
    return tab(spec, head, rows)
def write_all(R, RD, OUT, PH=None, COST=None):
    T = {"TA_error_taxonomy": lambda: ta_error_taxonomy(PH), "TA_benchmark_states": ta_benchmark_states, "TA_operating_points": lambda: ta_operating_points(R),
         "TA_rho_hat": lambda: ta_rho_hat(R), "TA_ci": lambda: ta_ci(PH), "TA_cegtr_traces": ta_cegtr_traces, "TA_cost_extended": lambda: ta_cost_extended(COST)}
    for k, fn in T.items(): open(f"{OUT}/{k}.tex", "w").write(fn() + "\n")
    print("appendix tables:", ", ".join(T))
if __name__ == "__main__":
    RES = sys.argv[1] if len(sys.argv) > 1 else "/home/tahirahmad/GROUND_project/GROUND_V4/results/v4_confirmatory.json"
    OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/tahirahmad/GROUND_project/paper_v4/generated"
    os.makedirs(OUT, exist_ok=True); RD = os.path.dirname(RES)
    opt = lambda p: json.load(open(p)) if os.path.exists(p) else None
    if not os.path.exists(RES): warn(f"{RES} missing")
    write_all(opt(RES), RD, OUT, opt(f"{RD}/v4_posthoc.json"), opt(f"{RD}/v4_cost.json"))
