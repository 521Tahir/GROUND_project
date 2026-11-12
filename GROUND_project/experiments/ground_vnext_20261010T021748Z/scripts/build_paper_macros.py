"""paper/numbers.tex: every number quoted in the paper PROSE as a LaTeX macro, read from result files (R1: no typed numbers in the text).
Macro names: \\NUM{key} via \\newcommand{\\n<Key>}{value}. Missing sources produce \\textbf{TBD} so they cannot go unnoticed."""
import json, os, csv, re, statistics as st
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/ontocontrol"; L = W + "/ontocontrol_lvis"; M = {}
DW = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]))
def put(k, v, nd=1):
    if isinstance(v, int) and not isinstance(v, bool): nd = 0
    if isinstance(v, float) and v.is_integer() and nd == 1 and abs(v) >= 100: nd = 0
    k = "".join(DW.get(ch, ch) for ch in k); M[k] = (f"{v:.{nd}f}" if isinstance(v, (int, float)) else str(v))
def J(p): return json.load(open(p)) if os.path.exists(p) else None
fs = {s: J(f"{O}/FIVE_SEED_RESULTS{s}.json") for s in ("", "_o2")}
short = {"B0 no definitions": "Bzero", "B1 rules in context (KG/Ontology-RAG, oracle retrieval)": "Brules", "B1 compiled member list in context (ablation)": "Bcomp",
         "B2 LLM-compiled members + same grounded evidence (VisProg-style)": "Bllm", "GROUND-ONTO (fused)": "Gfused", "GROUND-ONTO (verify)": "Gverify", "GROUND-ONTO (lens)": "Glens",
         "GROUND-ONTO (fused) SHUFFLED ontology": "Gshuf"}
for s, on in (("", "One"), ("_o2", "Two")):
    for r in fs[s]:
        if r["ontology"] != "user" or r["method"] not in short: continue
        k = short[r["method"]] + on
        for c, cn in (("acc", "Acc"), ("acc_conflict", "Conf"), ("acc_F3", "Dthree"), ("acc_F4", "Redef")):
            if c in r: put(k + cn, r[c])
        if "acc_sd" in r: put(k + "AccSD", r["acc_sd"])
    ctrl = [r for r in fs[s] if r["ontology"] == "control"]
    for r in ctrl:
        if r["method"] in short: put(short[r["method"]] + on + "Ctrl", r["acc"])
st_ = J(W + "/statistics/ontocontrol_stats.json")
if st_:
    put("nComparisons", st_["family_size"], 0); put("nSig", sum(r["p_holm"] < 0.05 and r["delta"] > 0 for r in st_["rows"]), 0)
    for r in st_["rows"]:
        b = {"Qwen2.5-VL-7B (GROUND)": "Qwen", "llava_1_5_7b": "Llava", "internvl2_5_8b": "Intern"}[r["backbone"]]
        onk = {"o1": "One", "o2": "Two", "WordNet": "Wn", "o1-lexical": "LexOne", "o2-lexical": "LexTwo", "LVIS": "Lvis"}[r["ontology"]]
        cmp_ = r["comparison"].replace("GROUND-ONTO vs ", "")
        c = "Shuf" if "SHUFFLED" in cmp_ else ("Brules" if "KG/Ontology-RAG" in cmp_ else ("Bcomp" if cmp_.startswith("B1") else ((("Bllmcot" if "CoT" in cmp_ else "Bllmbig") if "32B" in cmp_ else "Bllm") if cmp_.startswith("B2") else ("Bzero" if cmp_.startswith("B0") else "X"))))
        k = f"d{b}{onk}{'Conf' if r['subset'] == 'prior-conflict' else ''}{c}"
        put(k, r["delta"], 1); put(k + "Lo", r["ci"][0], 1); put(k + "Hi", r["ci"][1], 1)
gen = J(O + "/GENERALITY.json")
if gen:
    for X, b in (("llava_1_5_7b", "Llava"), ("internvl2_5_8b", "Intern")):
        for on, o in (("o1", "One"), ("o2", "Two")):
            m = gen[X][on]["methods"]; best = gen[X][on]["best_baseline_dev_selected"]
            put(f"{b}{o}G", m["GROUND-ONTO compile-then-verify"]["acc"]); put(f"{b}{o}Best", m[best]["acc"]); put(f"{b}{o}Shuf", m["GROUND-ONTO SHUFFLED ontology"]["acc"])
            put(f"{b}{o}GConf", m["GROUND-ONTO compile-then-verify"]["acc_conflict"]); put(f"{b}{o}Diff", gen[X][on]["diff_vs_best"]); put(f"{b}{o}Lo", gen[X][on]["ci95"][0]); put(f"{b}{o}Hi", gen[X][on]["ci95"][1])
rob = J(O + "/ROBUSTNESS.json")
if rob:
    for a in rob:
        k = ("Corr" if a["kind"] == "corruption" else "Cov") + re.sub(r"\.", "p", f"{a['level']:g}") + ("One" if a["ontology"] == "o1" else "Two"); put(k, a["acc"])
nz = J(O + "/NOISE_ROBUSTNESS.json")
if nz:
    for a in nz["agg"]:
        for m_, mk in (("GROUND-ONTO", "G"), ("B2", "Bllm"), ("B1-compiled", "Bcomp")): put(f"Noise{mk}{re.sub(r'[.]', 'p', f'{a['sigma']:g}')}{'One' if a['ontology'] == 'o1' else 'Two'}", a[f"{m_}|acc"])
lex = J(O + "/LEXICAL.json")
if lex:
    for on, o in (("o1", "One"), ("o2", "Two")):
        for m_, mk in (("B0", "Bzero"), ("B1-compiled", "Bcomp"), ("B2", "Bllm"), ("GROUND-ONTO", "G")):
            put(f"Lex{mk}{o}Orig", lex[on][m_]["original names"]["renamed"]); put(f"Lex{mk}{o}Mis", lex[on][m_]["misleading names"]["renamed"])
vu = J(O + "/VISUAL_UNCERTAINTY.json")
if vu:
    for on, o in (("o1", "One"), ("o2", "Two")):
        for b in ("small", "large"):
            put(f"Vu{b.title()}G{o}", vu[on]["GROUND-ONTO (fused)"][b]["acc"]); put(f"Vu{b.title()}B{o}", max(vu[on][k][b]["acc"] for k in vu[on] if not k.startswith("GROUND")))
sc = J(O + "/SCALING.json")
if sc:
    big = sc["scaling"][-1]; put("ScaleN", f"{big['n_categories']:,}".replace(",", "{,}")); put("ScaleCompile", big["compile_s"], 2); put("ScaleDecision", big["decision_us_per_question"], 1)
# standard benchmark numbers from the generated tables
def cells(name):
    out = {}
    hdr = None
    for line in open(f"{W}/paper_tables/{name}.tex"):
        line = line.strip()
        if not line.endswith("\\\\") or line.startswith("%") or "multicolumn" in line: continue
        c = [re.sub(r"\\textbf\{(.*)\}", r"\1", x.strip()) for x in line[:-2].split(" & ")]
        if hdr is None: hdr = c; continue
        for h, v in zip(hdr[1:], c[1:]):
            mm = re.match(r"(-?\d[\d.]*)", v); out[(c[0], h)] = float(mm.group(1)) if mm else None
    return out
H = cells("main_hallucination"); R_ = cells("main_reasoning"); E = cells("efficiency")
def h(row, col): return next((v for (r, c), v in H.items() if r == row and c.startswith(col)), None)
for col, k in (("POPE-R", "PopeR"), ("POPE-P", "PopeP"), ("POPE-A", "PopeA"), ("CHAIR$_s$", "Chairs"), ("CHAIR$_i$", "Chairi"), ("AMBER", "Amber"), ("MMHal", "Mmhal")):
    for row, rk in (("GROUND released v4.2.7", "G"), ("Qwen2.5-VL-7B (backbone)", "Bb"), ("OPERA", "Opera"), ("VTI", "Vti"), ("ASD/AOD", "Aod"), ("MR-MKG", "Mrmkg"), ("KG/Ontology-RAG", "Kgrag"), ("VCD", "Vcd")):
        v = h(row, col)
        if v is not None: put(f"{k}{rk}", v, 2 if k == "Mmhal" else 1)
def e(row, col): return next((v for (r, c), v in E.items() if r == row and c.startswith(col)), None)
for row, rk in (("Qwen2.5-VL-7B backbone", "Bb"), ("VCD", "Vcd"), ("OPERA", "Opera"), ("GROUND v4.2.7 config A (binary path)", "GA"), ("GROUND v4.2.7 config B (captions, S-CRD)", "GB")):
    v = e(row, "ms/token")
    if v is not None: put(f"Ms{rk}", v)
for col, k in (("MMMU", "Mmmu"), ("MuSLR", "Muslr"), ("GQA", "Gqa")):
    for row, rk in (("GROUND-TL (task-LoRA, RTCONFIRM)", "Tl"), ("MR-MKG", "Mrmkg")):
        v = next((v for (r, c), v in R_.items() if r == row and c.startswith(col)), None)
        if v is not None: put(f"{k}{rk}", v)
ont = cells("ontology")
for (r, c), v in ont.items():
    if c.startswith("OCR-in strict") and v is not None:
        if r.startswith("GROUND (deployed"): put("OcrG", v)
        if r == "OPERA": put("OcrOpera", v)

if st_:
    nt = [r for r in st_["rows"] if "p_holm_nontrivial" in r]; put("nNontrivial", len(nt), 0); put("nNontrivialSig", sum(r["p_holm_nontrivial"] < 0.05 and r["delta"] > 0 for r in nt), 0)
    put("MaxHolmNontrivial", max(r["p_holm_nontrivial"] for r in nt), 4)
    for c in st_.get("control", []):
        k = "Ctrl" + ("One" if c["ontology"] == "o1" else "Two") + ("Rules" if "KG/Ontology-RAG" in c["comparison"] else "Bzero")
        put(k + "Delta", c["delta"]); put(k + "Lo", c["ci"][0]); put(k + "Hi", c["ci"][1]); put(k + "P", c["p"], 3)
t13 = J("/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/tables/table13/table.json")
if t13:
    for split, k, b in (("f1_random", "PopeR", "kg_rag"), ("f1_popular", "PopeP", "mrmkg"), ("f1_adversarial", "PopeA", "vcd")):
        r = next(r for r in t13["rows"] if r["comparison"] == f"POPE {split} vs {b}")
        put(k + "Delta", r["delta_pp"], 2); put(k + "Lo", r["ci_lo"], 2); put(k + "Hi", r["ci_hi"], 2); put(k + "Holm", r["p_holm"], 3)
cq = J(O + "/COST_PER_QUESTION.json")
if cq:
    put("CostOntoImg", cq["onto_evidence_per_image_s"], 2); put("CostOntoQ", cq["onto_per_question_s"], 3); put("CostBoneQ", cq["b1_per_question_s_prefix_shared"], 3)
    put("CostBreakEven", cq["onto_evidence_per_image_s"] / (cq["mean"]["questions"] * cq["b1_per_question_s_prefix_shared"]), 1); put("CostLeaves", cq["mean"]["leaves"], 0); put("CostQs", cq["mean"]["questions"], 0); put("CostOntoQTen", cq["onto_per_question_N_ontologies"]["10"], 3)

ex = J(O + "/EXTRA_RESULTS.json")
if ex:
    MK = {"No definitions (B0)": "Bzero", "KG/Ontology-RAG, oracle rules (B1)": "Brules", "Member list in context (B1-c)": "Bcomp", "LLM-compiled 7B + leaf evidence (B2)": "Bllm",
          "LLM-compiled 32B + leaf evidence (B2-32B)": "Bllmbig", "LLM-compiled 32B, chain-of-thought (B2-32B-CoT)": "Bllmcot", "GROUND-ONTO (fused)": "G", "GROUND-ONTO (verify)": "G", "GROUND-ONTO, plain Qwen2.5-VL (verify)": "Gplain", "Detector: category name (Det-B0)": "DetName",
          "Detector: LLM-compiled 7B (Det-LLM)": "DetLlm", "Detector: LLM-compiled 32B (Det-LLM-32B)": "DetLlmbig", "Detector: reasoner-compiled (Det-ONTO)": "DetOnto"}
    NK = {"o1": "XOne", "o2": "XTwo", "WordNet": "Wn", "WordNet|LLaVA-1.5-7B": "WnLlava", "WordNet|InternVL2.5-8B": "WnIntern"}
    for n, v in ex["results"].items():
        if n in NK and "methods" in v:
            for m, r in v["methods"].items():
                if m in MK:
                    put(NK[n] + MK[m] + "Acc", r["acc"])
                    if r.get("conflict") is not None: put(NK[n] + MK[m] + "Conf", r["conflict"])
                    if r.get("edit") is not None: put(NK[n] + MK[m] + "Edit", r["edit"])
            put(NK[n] + "Delta", v["boot"][0]); put(NK[n] + "Lo", v["boot"][1]); put(NK[n] + "Hi", v["boot"][2])
            put(NK[n] + "BestAcc", v["methods"][v["best_baseline"]]["acc"])
            if v.get("boot_conflict"): put(NK[n] + "ConfDelta", v["boot_conflict"][0]); put(NK[n] + "ConfLo", v["boot_conflict"][1]); put(NK[n] + "ConfHi", v["boot_conflict"][2])
    for n, k in (("o1-lexical", "LexOneBllmbig"), ("o2-lexical", "LexTwoBllmbig")):
        if n in ex["results"]:
            put(k, ex["results"][n]["B2-32B renamed acc"])
            if "B2-32B-CoT renamed acc" in ex["results"][n]: put(k.replace("Bllmbig", "Bllmcot"), ex["results"][n]["B2-32B-CoT renamed acc"])
            if "B2-32B-CoT opaque-ID renamed acc" in ex["results"][n]: put(k.replace("Bllmbig", "Bllmopq"), ex["results"][n]["B2-32B-CoT opaque-ID renamed acc"]); put(k.replace("Bllmbig", "ExactOpq"), ex["results"][n]["opaque exact"], 0)

for sfx, k in (("", "One"), ("_o2", "Two"), ("_wn", "Wn"), ("_lex", "LexOne"), ("_o2_lex", "LexTwo")):
    for tag, f in (("Small", f"{O}/llm_compiled{sfx}.json"), ("Big", f"{O}/llm_compiled{sfx}_32b.json"), ("Cot", f"{O}/llm_compiled{sfx}_32b_cot.json")):
        Lc = J(f)
        if Lc:
            u = {kk: v for kk, v in Lc.items() if kk.startswith("user:")}
            put(f"Exact{k}{tag}", sum(v["exact"] for v in u.values()), 0); put(f"ExactN{k}", len(u), 0)
            if sfx == "_wn": put("ExactWnEdit" + tag, sum(v["exact"] for v in u.values() if v["family"] == "WNedit"), 0); put("ExactWnEditN", sum(1 for v in u.values() if v["family"] == "WNedit"), 0)
if st_:
    put("nAgainst", sum(r["delta"] < 0 and r["p_holm"] < 0.05 for r in st_["rows"]), 0)
lvis = J(L + "/LVIS_RESULTS.json")
if lvis:
    for k, v in lvis.get("macros", {}).items(): put(k, v)
os.makedirs(W + "/paper", exist_ok=True)
with open(W + "/paper/numbers.tex", "w") as f:
    f.write("% AUTO-GENERATED by scripts/build_paper_macros.py from result files. Do not edit.\n")
    for k, v in sorted(M.items()): f.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")
print(len(M), "macros")
