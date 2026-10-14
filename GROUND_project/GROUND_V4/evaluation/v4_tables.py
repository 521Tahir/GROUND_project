"""Generate every number the V4 paper uses from the confirmatory-analysis JSON (and the cost / detectability JSON): LaTeX macros
(paper_v4/generated/macros.tex), result tables (paper_v4/generated/T*.tex) and figure data (paper_v4/generated/*.csv). Nothing is typed by
hand; a missing input yields an explicit \\TBD cell that the macro checker (v4_check_paper.py) rejects. Usage:
    python3 v4_tables.py [results.json] [out_dir]"""
import csv, json, os, re, sys
RES = sys.argv[1] if len(sys.argv) > 1 else "/home/tahirahmad/GROUND_project/GROUND_V4/results/v4_confirmatory.json"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/tahirahmad/GROUND_project/paper_v4/generated"
os.makedirs(OUT, exist_ok=True); R = json.load(open(RES)); M = {}
def name(*parts):
    s = "V" + "".join(re.sub(r"[^A-Za-z]", "", p.title()) for p in parts)
    for d, w in zip("0123456789", ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")): s = s.replace(d, w)
    return s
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
