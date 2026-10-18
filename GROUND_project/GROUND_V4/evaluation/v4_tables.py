"""Generate every number the V4 paper uses from the confirmatory-analysis JSON (and the cost / detectability JSON): LaTeX macros
(paper_v4/generated/macros.tex), result tables (paper_v4/generated/T*.tex) and figure data (paper_v4/generated/*.csv). Nothing is typed by
hand; a missing input yields an explicit \\TBD cell that the macro checker (v4_check_paper.py) rejects. Usage:
    python3 v4_tables.py [results.json] [out_dir]"""
import csv, json, os, re, sys
RES = sys.argv[1] if len(sys.argv) > 1 else "/home/tahirahmad/GROUND_project/GROUND_V4/results/v4_confirmatory.json"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/tahirahmad/GROUND_project/paper_v4/generated"
os.makedirs(OUT, exist_ok=True); R = json.load(open(RES)); M = {}
DIG = dict(zip("0123456789", ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")))
def name(*parts):
    """macro name; digits are spelled out BEFORE non-letters are stripped (so H1/H2 and alpha_0.01/0.02 stay distinct)."""
    return "V" + "".join(re.sub(r"[^A-Za-z]", "", re.sub(r"\d", lambda m: " " + DIG[m.group(0)] + " ", p).title()) for p in parts)
def f1(x, sign=False): return "\\TBD" if x is None else (f"{x:+.1f}" if sign else f"{x:.1f}")
def mac(key, val): M[key] = val; return val
def met(prefix, m):
    if not m or "acc" not in m: return
    for k in ("acc", "macro_recall", "coverage", "unjustified_no", "selective_acc"):
        if m.get(k) is not None: mac(name(prefix, k), f1(m[k]))
    for s_, v in (m.get("recall") or {}).items():
        if v is not None: mac(name(prefix, "rec", s_), f1(v))
    mac(name(prefix, "n"), str(m["n"]))
def ci(prefix, d):
    if not d: return
    mac(name(prefix, "delta"), f1(d["delta"], True)); lo, hi = d.get("ci95") or d.get("ci90")
    mac(name(prefix, "lo"), f1(lo, True)); mac(name(prefix, "hi"), f1(hi, True))
    if "p_one_sided" in d: mac(name(prefix, "p"), f"{d['p_one_sided']:.4f}" if d["p_one_sided"] >= 1e-4 else "<0.0001")
# ---------------- primary system ----------------
mac("VAlpha", f"{R['alpha']:.2f}"); mac("VNCalfit", str(R["n_calfit"])); mac("VNCalconf", str(R["n_calconf"])); mac("VNTestImages", str(R["n_test_images"]))
met("pmh formal", R["partialmix_h"]["formal"]); met("pmh world", R["partialmix_h"]["world"]); met("pmh fixed", R["partialmix_h"]["fixed_ab"])
for k in ("rho_hat", "rho_one", "wmc_matched"): met(f"pmw {k}", R["partialmix_w"].get(k))
for k in ("rho_hat", "rho_one", "wmc_matched"): met(f"pmw strict {k}", (R["partialmix_w"].get("strict_gold") or {}).get(k))
for k in ("hybrid", "certified"): met(f"lvis {k}", (R.get("partialmix_lvis") or {}).get(k))
met("count", R.get("count_v4")); met("attr", R.get("attr_v4"))
if R.get("bool_v4"): mac("VBoolAcc", f1(R["bool_v4"]["acc"])); mac("VBoolT", f"{R['bool_v4']['t']:.2f}")
h2 = R["H2"]; mac("VHTwoN", str(h2["n_certified"])); mac("VHTwoErr", str(h2["errors"])); mac("VHTwoRealised", f1(100 * h2["realised"]))
mac("VHTwoBound", f1(100 * h2["mean_bound"]) if h2["mean_bound"] is not None else "\\TBD")
for k in ("p_below_bound", "p_exceeds_bound"):
    if h2.get(k) is not None: mac(name("htwo", k), f"{h2[k]:.4f}" if h2[k] >= 1e-4 else "<0.0001")
ci("hfour macro", R["H4"]["rho_hat_vs_one_world_macro"]); ci("hfour acc", R["H4"]["rho_hat_vs_one_world_acc"]); ci("hfour unj", R["H4"]["unjustified_no_wmc_minus_v4"])
if R.get("H1"): ci("hone", R["H1"]); mac("VHOneAgainst", R["H1"]["against"].replace("_", "\\_")); mac("VHOneCalconf", f1(R["H1"]["calconf_acc"]))
for k, v in (R.get("holm") or {}).items(): mac(name("holm", k), f"{v:.4f}" if v >= 1e-4 else "<0.0001")
for k, v in (R.get("ablations") or {}).items(): met(f"abl {k}", v)
for k, v in (R.get("rho_sensitivity") or {}).items(): met(f"rhos {k.replace('|', ' ')}", v)
h3 = R.get("H3") or {}
for k, v in h3.items():
    if k == "tost":
        for kk, vv in v.items(): ci(f"tost {kk}", vv); mac(name("tost", kk, "eq"), "yes" if vv["equivalent_within_1pt"] else "no")
    elif "_vs_" in k: mac(name("hthree", k, "only a"), str(v["cegtr_only"])); mac(name("hthree", k, "only b"), str(v["b2cot_only"])); mac(name("hthree", k, "p"), f"{v['p_one_sided']:.4f}")
    else:
        mac(name("tr", k, "correct"), str(v["correct"])); mac(name("tr", k, "n"), str(v["n"]))
        if "parsed" in v: mac(name("tr", k, "parsed"), str(v["parsed"]))
        if "mean_rounds" in v: mac(name("tr", k, "rounds"), f"{v['mean_rounds']:.2f}")
for k, v in (R.get("H5") or {}).items():
    if v.get("kappa_all") is not None: mac(name("hfive", k, "kappa"), f"{v['kappa_all']:.2f}")
    if v.get("kappa_determinate") is not None: mac(name("hfive", k, "kappadet"), f"{v['kappa_determinate']:.2f}")
    if v.get("agreement_unknown") is not None: mac(name("hfive", k, "unk"), f1(100 * v["agreement_unknown"]))
# ---------------- tables ----------------
def row(cells): return " & ".join(cells) + " \\\\"
def t1():
    """T1: three-state accuracy / macro-recall / coverage of GROUND-V4 and every complete baseline, per benchmark."""
    L = ["\\begin{tabular}{llrrrr}", "\\toprule", row(["Benchmark", "Method", "Acc.", "Macro-rec.", "Cov.", "Unj.\\ NO"]), "\\midrule"]
    ours = {"partialmix_h": R["partialmix_h"]["formal"], "partialmix_w": R["partialmix_w"]["rho_hat"], "partialmix_lvis": (R.get("partialmix_lvis") or {}).get("hybrid"),
            "count_v4": R.get("count_v4"), "attr_v4": R.get("attr_v4")}
    for b, bb in (R.get("baselines") or {}).items():
        rows = ([("GROUND-V4", ours[b])] if ours.get(b) else []) + [(k, v) for k, v in sorted(bb.items()) if isinstance(v, dict) and "acc" in v]
        for k, (meth, m) in enumerate(rows):
            L.append(row([b.replace("_", "-") if k == 0 else "", ("\\textbf{%s}" % meth) if meth == "GROUND-V4" else meth.replace("_", "\\_"),
                          f1(m["acc"]), f1(m.get("macro_recall")), f1(m["coverage"]), f1(m["unjustified_no"])]))
        if rows: L.append("\\midrule")
    L[-1] = "\\bottomrule"; L.append("\\end{tabular}"); return "\n".join(L)
open(f"{OUT}/T1_main.tex", "w").write(t1())
def t4():
    L = ["\\begin{tabular}{lrrrr}", "\\toprule", row(["Variant (PartialMix-H, formal gold)", "Acc.", "Macro-rec.", "Cov.", "Unj.\\ NO"]), "\\midrule",
         row(["GROUND-V4 (deployed)", f1(R["partialmix_h"]["formal"]["acc"]), f1(R["partialmix_h"]["formal"]["macro_recall"]), f1(R["partialmix_h"]["formal"]["coverage"]), f1(R["partialmix_h"]["formal"]["unjustified_no"])])]
    for k, m in (R.get("ablations") or {}).items():
        L.append(row([k.replace("_", "\\_"), f1(m["acc"]), f1(m.get("macro_recall")), f1(m["coverage"]), f1(m["unjustified_no"])]))
    L += ["\\bottomrule", "\\end{tabular}"]; return "\n".join(L)
open(f"{OUT}/T4_ablations.tex", "w").write(t4())

# ---------------- optional inputs written by the descriptive scripts ----------------
def opt(p):
    return json.load(open(p)) if os.path.exists(p) else None
RD = os.path.dirname(RES)
COST, CC, PH = opt(f"{RD}/v4_cost.json"), opt(f"{RD}/v4_certificates_change.json"), opt(f"{RD}/v4_posthoc.json")
BOOLM = opt(f"{RD}/v4_bool_metrics.json")   # descriptive Bool-V4 macro-recall/coverage/unjustified-NO for GROUND-V4 (v4_bool_metrics.py)
def esc(s): return str(s).replace("_", "\\_")
def tab(spec, head, rows):
    return "\n".join([f"\\begin{{tabular}}{{{spec}}}", "\\toprule", row(head), "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"])
def cicell(d): return "--" if not d else f"{f1(d['ci95'][0])}--{f1(d['ci95'][1])}"
def dcell(d): return "--" if not d else f"{f1(d['delta'], True)} [{f1(d['ci95'][0], True)}, {f1(d['ci95'][1], True)}]"
CI1 = (PH or {}).get("T1_ci", {})
# T1 with CIs (replaces the CI-free version when the post-hoc file exists)
if PH:
    L = []
    for b, mm in CI1.items():
        base = (R.get("baselines") or {}).get(b, {})
        for k, meth in enumerate(sorted(mm, key=lambda m: (m != "GROUND-V4", m))):
            d = mm[meth]; full = base.get(meth) or (PH.get("extra_baselines") or {}).get(b, {}).get(meth) or {}
            if meth == "GROUND-V4":
                full = {"partialmix_h": R["partialmix_h"]["formal"], "partialmix_w": R["partialmix_w"]["rho_hat"], "count_v4": R.get("count_v4"), "attr_v4": R.get("attr_v4"),
                        "partialmix_lvis": (R.get("partialmix_lvis") or {}).get("hybrid"), "bool_v4": BOOLM}.get(b) or {}
            L.append(row([esc(b) if k == 0 else "", ("\\textbf{%s}" % meth) if meth == "GROUND-V4" else esc(meth), f1(d["acc"]), cicell(d),
                          f1(full.get("macro_recall")), f1(full.get("coverage")), f1(full.get("unjustified_no")), dcell(d.get("ground_minus_method"))]))
        L.append("\\midrule")
    if L: L.pop()
    open(f"{OUT}/T1_main.tex", "w").write(tab("llrrrrrr", ["Benchmark", "Method", "Acc.", "95\\% CI", "Macro-rec.", "Cov.", "Unj.\\ NO", "GROUND$-$method [95\\% CI]"], L))
    for b, mm in (PH.get("T1_panel_gold") or {}).items():
        for meth, d in mm.items(): mac(name("panelgold", b, meth), f1(d["acc"])); mac(name("panelgold", b, meth, "n"), str(d["n"]))
# T2 reasoning-only controls (PartialMix-H TEST, formal gold)
pm = (R.get("baselines") or {}).get("partialmix_h", {}); rows2 = []
for meth in sorted(k for k in pm if k.startswith("reason") or k.startswith("vl32b") or k.startswith("incontext")):
    m = pm[meth]
    if not isinstance(m, dict) or "acc" not in m: rows2.append(row([esc(meth), "\\multicolumn{5}{c}{incomplete}"])); continue
    d = (CI1.get("partialmix_h") or {}).get(meth, {})
    rows2.append(row([esc(meth), f1(m["acc"]), cicell(d), f1(m.get("macro_recall")), f1(m["unjustified_no"]), dcell(d.get("ground_minus_method"))]))
open(f"{OUT}/T2_reasoning.tex", "w").write(tab("lrrrrr", ["Method (PartialMix-H)", "Acc.", "95\\% CI", "Macro-rec.", "Unj.\\ NO", "GROUND$-$method"], rows2))
# T3 translators (Bool-V4 formula correctness; fragment translations descriptive)
h3 = R.get("H3") or {}; rows3 = []
for k in sorted(k for k in h3 if k != "tost" and "_vs_" not in k):
    v = h3[k]; tost = (h3.get("tost") or {}).get(k)
    rows3.append(row([esc(k), f"{v['correct']}/{v['n']}", str(v.get("parsed", "--")), f"{v['mean_rounds']:.2f}" if "mean_rounds" in v else "--",
                      f"{v['gen_tokens_mean']:.0f}" if "gen_tokens_mean" in v else "--", (f"{f1(tost['delta'], True)} [{f1(tost['ci90'][0], True)}, {f1(tost['ci90'][1], True)}]" if tost else "--")]))
open(f"{OUT}/T3_translators.tex", "w").write(tab("lrrrrr", ["Translator", "Correct", "Parsed", "Rounds", "Tokens", "$\\Delta$acc vs ref.\\ [90\\% CI]"], rows3))
with open(f"{OUT}/translators.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["template", "method", "acc"])
    for k in sorted(k for k in h3 if k != "tost" and "_vs_" not in k):
        tmpl = k.split(":")[1] if k.startswith("fragment:") else "bool_v4"; meth = k.split(":")[-1] if k.startswith("fragment:") else k
        w.writerow([tmpl, meth, f"{100 * h3[k]['correct'] / max(1, h3[k]['n']):.2f}"])
# T5 certificates
if CC:
    rows5 = []
    for al, v in CC["T5"].items():
        rows5.append(row([al, str(v["certified_determinate"]), str(v["errors"]), f1(100 * v["realised_error"]), f1(100 * v["mean_bound"]) if v["mean_bound"] is not None else "--",
                          f1(100 * v["mean_bound_independent"]) if v["mean_bound_independent"] is not None else "--",
                          f"{v['witness_size']['mean']:.2f}" if v["witness_size"]["mean"] is not None else "--",
                          f"{v['verifier_ms']['p50']:.1f}" if v.get("verifier_ms") else "--"]))
        for kk in ("certified_determinate", "errors"): mac(name("cert", al, kk), str(v[kk]))
        mac(name("cert", al, "realised"), f1(100 * v["realised_error"]))
        if v["mean_bound"] is not None: mac(name("cert", al, "bound"), f1(100 * v["mean_bound"]))
    open(f"{OUT}/T5_certificates.tex", "w").write(tab("rrrrrrrr", ["$\\alpha$", "Certified", "Errors", "Realised (\\%)", "Bound (\\%)", "Bound indep.", "Witness", "Verify ms"], rows5))
    tam = CC["T5"]["0.05"].get("tamper", {})
    for k, v in tam.items(): mac(name("tamper", k), str(v))
    with open(f"{OUT}/conformal_bound.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["alpha", "realised", "bound", "bound_ind"])
        for al, v in CC["T5"].items():
            if v["mean_bound"] is not None: w.writerow([al, f"{100 * v['realised_error']:.3f}", f"{100 * v['mean_bound']:.3f}", f"{100 * v['mean_bound_independent']:.3f}"])
    rows6 = []
    with open(f"{OUT}/change.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["idx", "version", "added", "removed", "changed", "stale", "valid"])
        for k, tr in enumerate(CC["T6_real"] + CC["T6_policy"]):
            lab = tr.get("to") or tr.get("edit"); st = tr.get("stale_certificates_detected"); va = tr.get("unchanged_certificates_still_valid")
            rows6.append(row([esc(lab), str(tr["concepts_added"]), str(tr["concepts_removed"]), str(tr["definitions_changed"]),
                              f"{st[0]}/{st[1]}" if st else "--", f"{va[0]}/{va[1]}" if va else "--", str(tr.get("answers_changed", "--")), str(tr.get("new_leaf_queries_per_image", "--")),
                              ("yes" if tr["incremental_equals_full"] else "NO") if "incremental_equals_full" in tr else "--"]))
            w.writerow([k, lab, tr["concepts_added"], tr["concepts_removed"], tr["definitions_changed"], st[0] if st else 0, va[0] if va else 0])
    open(f"{OUT}/T6_change.tex", "w").write(tab("lrrrrrrrr", ["Change", "Added", "Removed", "Changed", "Stale rejected", "Unchanged valid", "Answers changed", "New leaves", "Incr.=full"], rows6))
    mac("VCcImages", str(CC["n_images"]))
# T7 cost
if COST:
    rows7 = []; S = COST["summary_seconds"]
    for wl in ("W1", "W2", "W3", "W4"):
        rows7.append(row([wl] + [f"{S[p_][wl]['p50']:.2f} / {S[p_][wl]['p95']:.2f}" for p_ in ("ground_full", "ground_nodet", "b1_cached")]))
        for p_ in ("ground_full", "ground_nodet", "b1_cached"): mac(name("cost", wl, p_, "pfifty"), f"{S[p_][wl]['p50']:.2f}"); mac(name("cost", wl, p_, "pninetyfive"), f"{S[p_][wl]['p95']:.2f}")
    open(f"{OUT}/T7_cost.tex", "w").write(tab("lrrr", ["Workload", "GROUND-V4 (p50 / p95 s)", "w/o detectors", "In-context B1, cached"], rows7))
    mac("VCostImages", str(COST["images"])); mac("VCostPeakMem", f"{COST['peak_gpu_mem_gb']:.1f}")
    for k, v in COST["fixed_costs_s"].items(): mac(name("cost fixed", k), f"{v:.1f}")
# T8 panel
if PH and PH.get("T8"):
    rows8 = []
    for nm, v in PH["T8"].items():
        if nm == "pairwise_kappa": continue
        rows8.append(row([esc(nm), str(v["n"]), f"{v['kappa_all']:.2f}" if v["kappa_all"] is not None else "--", f"{v['kappa_determinate']:.2f}" if v["kappa_determinate"] is not None else "--",
                          f1(100 * v["agreement_unknown"]) if v["agreement_unknown"] is not None else "--"]))
        if v["kappa_all"] is not None: mac(name("panel", nm, "kappa"), f"{v['kappa_all']:.2f}")
    open(f"{OUT}/T8_panel.tex", "w").write(tab("lrrrr", ["Judge", "Items", "$\\kappa$ (all)", "$\\kappa$ (determinate)", "UNKNOWN agr.\\ (\\%)"], rows8))
# T9 renaming
if PH and PH.get("T9"):
    rows9 = []
    for b, mm in PH["T9"].items():
        conds = sorted({c for v in mm.values() for c in v})
        rows9.append("\\multicolumn{%d}{l}{\\textit{%s} (%s)} \\\\" % (1 + len(conds), esc(b), ", ".join(conds)))
        for meth in sorted(mm, key=lambda m: (m != "GROUND-V4", m)):
            rows9.append(row([esc(meth)] + [f"{f1(mm[meth][c]['acc'])} [{f1(mm[meth][c]['ci95'][0])}, {f1(mm[meth][c]['ci95'][1])}]" if c in mm[meth] else "--" for c in conds]))
    open(f"{OUT}/T9_renaming.tex", "w").write(tab("l" + "r" * 4, ["Method", "\\multicolumn{4}{c}{accuracy by name condition [95\\% CI]}"], rows9))
# risk-coverage curve: GROUND-V4 alpha sweep and baselines' single operating points
with open(f"{OUT}/riskcov.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["method", "coverage", "risk"])
    for k, m in sorted((R.get("ablations") or {}).items()):
        if k.startswith("alpha_") and m.get("selective_acc") is not None: w.writerow(["GROUND-V4", f"{m['coverage']:.2f}", f"{100 - m['selective_acc']:.2f}"])
    m = R["partialmix_h"]["formal"]
    if m.get("selective_acc") is not None: w.writerow(["GROUND-V4", f"{m['coverage']:.2f}", f"{100 - m['selective_acc']:.2f}"])
    for k, m in sorted(pm.items()):
        if isinstance(m, dict) and m.get("selective_acc") is not None: w.writerow([k, f"{m['coverage']:.2f}", f"{100 - m['selective_acc']:.2f}"])

# ---------------- macros under the names the paper uses (aliases of the keys above + benchmark / setup facts) ----------------
import glob as _glob, datetime as _dt
OVD = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/ontocontrol/v4"
def nq(b, sp): return sum(1 for _ in open(f"{OVD}/{sp}_{b}.jsonl"))
for b, k in (("partialmix_h", "Pmh"), ("partialmix_w", "Pmw"), ("partialmix_lvis", "Lvis"), ("bool_v4", "Bool"), ("count_v4", "Count"), ("attr_v4", "Attr")):
    for sp in ("dev", "test"): mac(f"VBench{k}{sp.title()}N", str(nq(b, sp)))
GV = json.load(open(f"{OVD}/GOLD_VERIFICATION.json")); mac("VGoldMismatches", str(sum(n for v in GV.values() for kk, n in v.items() if kk != "ok")))
OH = json.load(open(f"{OVD}/ontology_partialmix_h.json"))["ontology"]
mac("VNGptConcepts", str(sum(v.get("family") == "GPT-COCO" for v in OH.values()))); mac("VNGptOpen", str(sum(v.get("family") == "GPT-COCO" and v.get("declared") == "open" for v in OH.values())))
HY = json.load(open(f"{OVD}/hyponyms_v4.json")); mac("VNHypConcepts", str(len(HY))); mac("VNHyponyms", str(sum(len(v) for v in HY.values())))
DT = opt(f"{RD}/v4_cegtr_detectability.json")
if DT: mac("VCegtrRefHard", str(DT["reference_violations"])); mac("VCegtrRefAdvisory", str(DT["reference_advisory"]))
gh = 0.0
for jf in _glob.glob("/ceph_data/tahirahmad/GROUND_v2/queue_vn89/done/V4*.json") + _glob.glob("/ceph_data/tahirahmad/GROUND_v2/queue_vn89/failed/V4*.json"):
    j = json.load(open(jf))
    if "smoke" in j["run_id"] or "_launched_at" not in j or "finished_at" not in j: continue
    dur = _dt.datetime.fromisoformat(j["finished_at"]).timestamp() - j["_launched_at"]; gh += max(0.0, dur) / 3600 * (2 if "OC_TP=2" in j["cmd"] else 1)
mac("VGPUHours", f"{gh:.0f}")
if R.get("ab_selected"): mac("VAbA", f"{R['ab_selected'][0]:.2f}"); mac("VAbB", f"{R['ab_selected'][1]:.2f}")
def alias(dst, src):
    if src in M: M[dst] = M[src]
for x in ("Delta", "Lo", "Hi", "P"): alias(f"VHOne{x}", f"VHone{x}"); alias(f"VHFourMacro{x}", f"VHfourMacro{x}"); alias(f"VHFourUnj{x}", f"VHfourUnj{x}")
alias("VHTwoPBelow", "VHtwoPBelowBound")
for h in ("One", "Two", "Three", "Four"): alias(f"VHolmH{h}", f"VHolmH{h}")
pair = next((k for k in h3 if k.endswith("_vs_qwen25_32b_b2cot") and k.startswith("qwen25_32b_cegtr")), None)
if pair:
    mac("VHThreeCegtrCorrect", str(h3["qwen25_32b_cegtr"]["correct"])) if "qwen25_32b_cegtr" in h3 else None
    mac("VHThreeBTwoCotCorrect", str(h3["qwen25_32b_b2cot"]["correct"])) if "qwen25_32b_b2cot" in h3 else None
    mac("VHThreeN", str(h3["qwen25_32b_cegtr"]["n"])) if "qwen25_32b_cegtr" in h3 else None
    mac("VHThreeP", f"{h3[pair]['p_one_sided']:.4f}")
tq = (h3.get("tost") or {}).get("qwen25_32b_cegtr")
if tq: mac("VHThreeTostDelta", f1(tq["delta"], True)); mac("VHThreeTostLo", f1(tq["ci90"][0], True)); mac("VHThreeTostHi", f1(tq["ci90"][1], True)); mac("VHThreeTostEq", "yes" if tq["equivalent_within_1pt"] else "no")
pmj = ((PH or {}).get("T8") or {}).get("panel_majority") or ((R.get("H5") or {}).get("panel_majority"))
if pmj:
    if pmj.get("kappa_determinate") is not None: mac("VHFivePanelKappaDet", f"{pmj['kappa_determinate']:.2f}")
    if pmj.get("agreement_unknown") is not None: mac("VHFivePanelAgreeUnk", f1(100 * pmj["agreement_unknown"]))
j2 = (PH or {}).get("H2_joint")
if j2: mac("VHTwoJointRealised", f1(100 * j2["realised"])); mac("VHTwoJointBound", f1(100 * j2["mean_bound"]))
# ---------------- figure data ----------------
with open(f"{OUT}/rho_sensitivity.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["rho", "point", "acc", "macro", "coverage", "unj"])
    for k, m in (R.get("rho_sensitivity") or {}).items():
        lab, pt = k.split("|"); w.writerow([{"0": 0, "0.5x": 0.5, "1x": 1, "2x": 2, "one": 3}[lab], pt, f"{m['acc']:.2f}", f"{m['macro_recall']:.2f}", f"{m['coverage']:.2f}", f"{m['unjustified_no']:.2f}"])
with open(f"{OUT}/alpha_sweep.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["alpha", "acc", "coverage", "selective_acc"])
    for k, m in sorted((R.get("ablations") or {}).items()):
        if k.startswith("alpha_"): w.writerow([k[6:], f"{m['acc']:.2f}", f"{m['coverage']:.2f}", f"{(m['selective_acc'] or 0):.2f}"])
    m = R["partialmix_h"]["formal"]; w.writerow([R["alpha"], f"{m['acc']:.2f}", f"{m['coverage']:.2f}", f"{(m['selective_acc'] or 0):.2f}"])
with open(f"{OUT}/forest.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["label", "delta", "lo", "hi"])
    for lab, d in (("H1", R.get("H1")), ("H4 macro", R["H4"]["rho_hat_vs_one_world_macro"]), ("H4 unj.", R["H4"]["unjustified_no_wmc_minus_v4"])):
        if d: w.writerow([lab, f"{d['delta']:.2f}", f"{d['ci95'][0]:.2f}", f"{d['ci95'][1]:.2f}"])
with open(f"{OUT}/macros.tex", "w") as fh:
    fh.write("% AUTO-GENERATED by GROUND_V4/evaluation/v4_tables.py from " + os.path.basename(RES) + " -- do not edit\n")
    fh.write("\\providecommand{\\TBD}{\\textbf{TBD}}\n")
    for k in sorted(M): fh.write(f"\\newcommand{{\\{k}}}{{{M[k]}}}\n")
print(len(M), "macros;", sum("TBD" in v for v in M.values()), "TBD")
# ---------------- appendix / analysis tables TA_*.tex (same inputs; missing inputs -> TBD table + warning) ----------------
import v4_tables_appendix; v4_tables_appendix.write_all(R, RD, OUT, PH, COST)
