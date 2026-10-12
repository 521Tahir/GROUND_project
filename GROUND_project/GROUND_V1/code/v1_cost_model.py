"""W5 measured cost model. Unit costs are MEASURED (sources in brackets); totals are their composition under explicit workload parameters,
which is the only place a formula enters. Nothing here is fitted.
Units:
  t_pre    image prefill (vision encoder + image prefix)                       [COST_PER_QUESTION.json mean.prefill_s]
  t_leaf   one cached-prefix leaf yes/no query                                  [COST_PER_QUESTION.json mean.leaf_s_mean]
  t_owl    OWLv2 scoring of the 80 leaves for one image                         [VNOWL job log progress lines]
  t_b1c    one in-context question with a shared image prefix (B1-c / B1)       [COST_PER_QUESTION.json b1_per_question_s_prefix_shared]
  t_cot7 / t_cot32   direct multimodal CoT per question (7B / VL-32B)           [direct_cot*.jsonl 'seconds']
  t_vl32   VL-32B in-context forward per question                               [baselines_*_vl32b.jsonl 's_B1_compiled']
  t_comp   32B-CoT compile per category (generation only) and model load         [llm_compiled*_32b_cot*.json gen_s; log 'LOAD']
  t_sym    symbolic compile per category                                        [measured below]
  t_dec    CPU decision per question from cached evidence (warm)                 [measured below]
Workload: N images, O ontologies (each K categories), q questions per image and ontology, E edits per ontology (each edit recompiles one category).
  GROUND-ONTO (cache)    cold: N (t_pre + |V_needed| t_leaf + t_owl) + O K t_sym + N O q t_dec ; a new ontology / edit on cached images: O K t_sym + N O q t_dec only
  GROUND-ONTO (on demand, sequential)  N t_pre + N O q E[visited] t_leaf     (no cache; P5 identical answers)
  B2-32B-CoT + evidence  the GROUND-ONTO cache cost + (O K + E) t_comp + t_load
  B1-c in context        N t_pre + N O q t_b1c
  Direct CoT             N O q t_cot
Writes results/TABLE_DATA/cost_model.json and results/FIGURE_DATA/cost_curves.json."""
import json, os, re, time, glob, sys
import numpy as np
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/ontocontrol"; V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"
sys.path.insert(0, V1 + "/code")
from v1_fragment_compiler import compile_tbox, decide, CompileResult
CPQ = json.load(open(f"{O}/COST_PER_QUESTION.json"))
pr = [tuple(map(float, m)) for m in re.findall(r"^(\d+)/450 (\d+)s", open("/ceph_data/tahirahmad/GROUND_v2/logs/VNOWL_b83203f4b5_s0.log").read(), re.M)]
U = {"t_pre": CPQ["mean"]["prefill_s"], "t_leaf": CPQ["mean"]["leaf_s_mean"], "t_b1c": CPQ["b1_per_question_s_prefix_shared"], "t_b1_noreuse": CPQ["b1_per_question_s_no_reuse"],
     "t_owl": (pr[-1][1] - pr[0][1]) / (pr[-1][0] - pr[0][0])}
def mean_field(files, fld):
    v = [json.loads(l).get(fld) for f in files if os.path.exists(f) for l in open(f)]; v = [x for x in v if x is not None]
    return (float(np.mean(v)), len(v)) if v else (None, 0)
U["t_cot7"], U["n_cot7"] = mean_field(sorted(set(glob.glob(f"{O}/direct_cot*.jsonl")) - set(glob.glob(f"{O}/direct_cot*_vl32b.jsonl"))), "seconds")
U["tok_cot7"], _ = mean_field(sorted(set(glob.glob(f"{O}/direct_cot*.jsonl")) - set(glob.glob(f"{O}/direct_cot*_vl32b.jsonl"))), "gen_tokens")
U["t_cot32"], U["n_cot32"] = mean_field(glob.glob(f"{O}/direct_cot*_vl32b.jsonl"), "seconds")
U["tok_cot32"], _ = mean_field(glob.glob(f"{O}/direct_cot*_vl32b.jsonl"), "gen_tokens")
U["t_vl32"], U["n_vl32"] = mean_field(glob.glob(f"{O}/baselines_test_user*_vl32b.jsonl"), "s_B1_compiled")
cs = [v["gen_s"] for f in glob.glob(f"{O}/llm_compiled*_32b_cot*.json") for k, v in json.load(open(f)).items() if isinstance(v, dict) and v.get("gen_s") is not None]
ct = [v["gen_tokens"] for f in glob.glob(f"{O}/llm_compiled*_32b_cot*.json") for k, v in json.load(open(f)).items() if isinstance(v, dict) and v.get("gen_tokens") is not None]
U["t_comp"], U["n_comp"], U["tok_comp"] = (float(np.mean(cs)) if cs else None), len(cs), (float(np.mean(ct)) if ct else None)
loads = [float(m) for f in glob.glob("/ceph_data/tahirahmad/GROUND_v2/logs/V1ST*.log") + glob.glob("/ceph_data/tahirahmad/GROUND_v2/logs/V1Tx*.log") for m in re.findall(r"DONE [\d.]+ LOAD ([\d.]+)", open(f).read())]
U["t_load32"] = float(np.mean(loads)) if loads else None
# fallback for t_comp when no instrumented run exists yet: (total DONE time of the original CoT compile runs) / categories, an UPPER bound (includes load)
if U["t_comp"] is None:
    tot = []
    for f in glob.glob("/ceph_data/tahirahmad/GROUND_v2/logs/VNCOTx*.log"):
        m = re.findall(r"DONE ([\d.]+)", open(f).read()); n = len(re.findall(r"^user ", open(f).read(), re.M))
        if m and n: tot.append(float(m[-1]) / n)
    U["t_comp_upper_incl_load"] = float(np.mean(tot)) if tot else None
# symbolic compile and warm decision, measured here (CPU)
UO = json.load(open(f"{O}/user_ontology_wn.json")); V = sorted({c for v in UO.values() for c in v["members"]} | set(json.loads(open(f"{O}/leafscores_fast_gx23_s0.jsonl").readline())["m"]))
T = {k: {"rules": v["rules"]} for k, v in UO.items()}; t = time.perf_counter()
for _ in range(200): R = compile_tbox(T, V)
U["t_sym"] = (time.perf_counter() - t) / (200 * len(T))
LF = [json.loads(l) for l in open(f"{O}/leafscores_fast_gx23_s0.jsonl")]; t = time.perf_counter(); n = 0
for r in LF[:300]:
    for k, res in R.items():
        ld = {c: int(0.7005 * r["m"][c] + 0.8221 * (r["e_hat"].get(c) or 0) + 1.1399 > 1.2447) for c in res.leaves}; decide(res, ld); n += 1
U["t_dec"] = (time.perf_counter() - t) / n
AG = json.load(open(V1 + "/results/TABLE_DATA/aggregation.json"))
U["visited_seq_o1"] = [v for k, v in AG["o1"].items() if "daptive" in k][0]["mean_leaves_visited"]
V_needed = 80
def costs(N, O_, K, q, E=0, edits=False):   # edits=True: O_ versions of ONE ontology, each later version = one single-category edit
    c = {}
    c["GROUND-ONTO cold (cache all leaves)"] = N * (U["t_pre"] + V_needed * U["t_leaf"] + U["t_owl"]) + O_ * K * U["t_sym"] + N * O_ * q * U["t_dec"]
    c["GROUND-ONTO warm (evidence cached)"] = O_ * K * U["t_sym"] + N * O_ * q * U["t_dec"]
    c["GROUND-ONTO on demand (sequential, no cache)"] = N * (U["t_pre"] + U["t_owl"]) + N * O_ * q * U["visited_seq_o1"] * U["t_leaf"]
    tc = U["t_comp"] if U["t_comp"] is not None else U.get("t_comp_upper_incl_load")
    if tc is not None: c["B2-32B-CoT compile + cached evidence"] = c["GROUND-ONTO cold (cache all leaves)"] + ((K + O_ - 1) if edits else (O_ * K + E)) * tc + (U["t_load32"] or 0)
    c["B1-c in context (7B)"] = N * U["t_pre"] + N * O_ * q * U["t_b1c"]
    if U["t_vl32"]: c["B1-c in context (VL-32B)"] = N * O_ * q * U["t_vl32"]
    if U["t_cot7"]: c["Direct CoT (7B)"] = N * O_ * q * U["t_cot7"]
    if U["t_cot32"]: c["Direct CoT (VL-32B)"] = N * O_ * q * U["t_cot32"]
    return c
scen = {"OntoControl o1 TEST (N=300, O=1, K=29, q=10.9)": (300, 1, 29, 10.9), "10 ontologies on the same images": (300, 10, 29, 10.9),
        "1,000 images, 1 ontology, 3 q/image": (1000, 1, 29, 3), "1,000 images, 1 ontology + 49 single-category edits (50 versions)": (1000, 50, 29, 3, 0, True),
        "single image, single question": (1, 1, 29, 1)}
OUT = {"units": U, "scenarios": {k: costs(*v) for k, v in scen.items()}}
curve = {"questions_per_image_per_ontology": [1, 2, 5, 10, 20], "ontologies": [1, 2, 5, 10, 20, 50]}
OUT["curves"] = {f"O={o}": {m: [costs(300, o, 29, q)[m] / (300 * o * q) for q in curve["questions_per_image_per_ontology"]] for m in costs(1, 1, 29, 1)} for o in curve["ontologies"]}
OUT["curve_axes"] = curve
# break-even: number of ontologies O at which GROUND-ONTO cold total < B1-c 7B total (q fixed at the benchmark's 10.9)
for q in (1, 3, 10.9):
    be = next((o for o in range(1, 1000) if costs(300, o, 29, q)["GROUND-ONTO cold (cache all leaves)"] < costs(300, o, 29, q)["B1-c in context (7B)"]), None)
    OUT.setdefault("break_even_ontologies_vs_B1c7B", {})[str(q)] = be
os.makedirs(V1 + "/results/FIGURE_DATA", exist_ok=True)
json.dump(OUT, open(V1 + "/results/TABLE_DATA/cost_model.json", "w"), indent=1)
json.dump({"curves": OUT["curves"], "axes": curve}, open(V1 + "/results/FIGURE_DATA/cost_curves.json", "w"), indent=1)
print(json.dumps(U, indent=0))
for k, v in OUT["scenarios"].items(): print(k, {m: round(x, 1) for m, x in v.items()})
print("break-even", OUT["break_even_ontologies_vs_B1c7B"])
