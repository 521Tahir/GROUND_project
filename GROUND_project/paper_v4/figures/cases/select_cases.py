"""Failure-case selection for paper_v4 Figure fig:cases (descriptive; CPU only; reads existing evidence and the confirmatory operating point).
Rule, fixed before any case was inspected: for each error class of the error taxonomy (perception, determinacy, interpretation), the first
PartialMix-H TEST error of GROUND-V4 (formal gold) in the order (image id, concept name). The system's TEST answers are recomputed at the
confirmatory operating point exactly as v4_posthoc.py does (vc.run_bench) and the class is assigned by the same rule as v4_posthoc.py's
error taxonomy; the script asserts that the recomputed error and class counts equal those in v4_posthoc.json. Writes cases.json, cases.tex
(one figure panel per selected case: formula leaves with their certified decisions and COCO labels, answer, gold, class), and copies the
images (downscaled) to case<k>.jpg. COCO boxes of the formula's leaves are drawn from the COCO instance annotations."""
import json, os, sys, zipfile, io
sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V4/evaluation")
import v4_confirmatory as vc
HERE = os.path.dirname(os.path.abspath(__file__))
CONF = json.load(open("/home/tahirahmad/GROUND_project/GROUND_V4/results/v4_confirmatory.json"))
PH = json.load(open("/home/tahirahmad/GROUND_project/GROUND_V4/results/v4_posthoc.json"))
p = vc.P(); ctx = {"p": p, "thr": vc.crc_per_leaf(p, vc.ALPHA), "iv": vc.va_per_leaf(p)}; vc.HYP_VA = vc.make_hyp_va()
a, b_ = CONF["ab_selected"]; RB = vc.run_bench("partialmix_h", ctx=ctx, a=a, b_=b_); Tq = vc.qs("partialmix_h", "test")
C = vc.Compiler(vc.tb(vc.onto("partialmix_h")["ontology"]), vc.COCO)
def wrong_dec(d, y): return (d == "T" and not y) or (d == "F" and y)
def perc(q, f):
    i = q["image_id"]
    for v in sorted(x for x in vc._vars(f) if not x.startswith("?")):
        y = vc.coco_y(i, v); lo, hi = ctx["iv"](i, v)
        if wrong_dec(vc.leaf_decision(ctx["p"](i, v), ctx["thr"][v]), y) or (y and hi < 0.5) or (not y and lo > 0.5): return True
    return False
errs = []
for (x, cert, _), q in zip(RB, Tq):
    g = q["gold3"]
    if x == g: continue
    f = vc.concept_formula(C, q["category"]); det = (x in ("YES", "NO") and g == "UNKNOWN") or (x == "UNKNOWN" and g in ("YES", "NO"))
    cl = "perception" if (f is not None and perc(q, f)) else "determinacy" if det else "interpretation"
    errs.append((q["image_id"], q["category"], x, g, cl, cert, q))
tax = PH["error_taxonomy"]["methods"]["GROUND-V4"]
assert len(errs) == tax["errors"], (len(errs), tax["errors"])
for cl in ("perception", "determinacy", "interpretation"): assert sum(e[4] == cl for e in errs) == tax[cl], cl
def render(f):
    k = next(iter(f))
    if k == "leaf": return f["leaf"]
    if k == "missing": return f["missing"]
    if k == "not": return "not " + render(f["not"])
    return "(" + (" %s " % k).join(render(x) for x in f[k]) + ")"
sel = []
for cl in ("perception", "determinacy", "interpretation"):
    cand = sorted((e for e in errs if e[4] == cl), key=lambda e: (e[0], e[1]))
    if cand: sel.append(cand[0])
ANN = "/ceph_data/tahirahmad/GROUND_v2/data/coco/annotations_trainval2014.zip"
INST = {}
def inst_of(split):
    if split not in INST:
        with zipfile.ZipFile(ANN) as z: INST[split] = json.load(z.open(f"annotations/instances_{split}.json"))
    return INST[split]
out = []; tex = []
from PIL import Image
for k, (i, cat, x, g, cl, cert, q) in enumerate(sel, 1):
    f = vc.concept_formula(C, cat); leaves = sorted(v for v in vc._vars(f) if not v.startswith("?")); ext = sorted(v[1:] for v in vc._vars(f) if v.startswith("?"))
    dec = {v: vc.leaf_decision(ctx["p"](i, v), ctx["thr"][v]) for v in leaves}; lab = {v: vc.coco_y(i, v) for v in leaves}
    with zipfile.ZipFile(f"/ceph_data/tahirahmad/GROUND_v2/data/coco/{q['zip']}.zip") as z:
        nm = next(n for n in z.namelist() if n.endswith(q["file"])); im = Image.open(io.BytesIO(z.read(nm))).convert("RGB")
    W, H = im.size; s = 480 / max(W, H); im.resize((round(W * s), round(H * s))).save(f"{HERE}/case{k}.jpg", quality=85)
    inst = inst_of(q["zip"]); cats = {c_["id"]: c_["name"] for c_ in inst["categories"]}
    boxes = [(cats[an["category_id"]], [an["bbox"][0] / W, 1 - (an["bbox"][1] + an["bbox"][3]) / H, (an["bbox"][0] + an["bbox"][2]) / W, 1 - an["bbox"][1] / H])
             for an in inst["annotations"] if an["image_id"] == i and cats[an["category_id"]] in leaves]
    wrong = [v for v in leaves if wrong_dec(dec[v], lab[v])]
    out.append({"case": k, "image_id": i, "file": q["file"], "concept": cat, "name_cond": q.get("name_cond"), "formula": render(f), "leaves": leaves,
                "external": ext, "decisions": dec, "coco_labels": lab, "false_determinate": wrong, "answer": x, "certified": cert, "gold": g, "class": cl,
                "boxes": boxes, "aspect": H / W})
json.dump(out, open(f"{HERE}/cases.json", "w"), indent=1)
esc = lambda s: str(s).replace("&", "\\&").replace("_", "\\_").replace("#", "\\#")
for c in out:
    wd = 0.22; ht = wd * c["aspect"]
    dl = "; ".join(f"{esc(v)}: {c['decisions'][v]}{' (label ' + ('present' if c['coco_labels'][v] else 'absent') + ')' if v in c['false_determinate'] or c['decisions'][v] != 'U' else ''}" for v in c["leaves"])
    ov = "".join(f"\\draw[gvBound, thick] ($(im.south west)!{b[0]:.3f}!(im.south east) + (0,{b[1] * ht:.3f}\\textwidth)$) rectangle ($(im.south west)!{b[2]:.3f}!(im.south east) + (0,{b[3] * ht:.3f}\\textwidth)$);"
                 for nm_, b in c["boxes"] if nm_ in c["false_determinate"] or not c["false_determinate"])
    tex.append("\\begin{minipage}[t]{%.2f\\textwidth}\\centering\n\\begin{tikzpicture}\\node[anchor=south west, inner sep=0] (im) at (0,0) {\\includegraphics[width=%.2f\\textwidth]{figures/cases/case%d.jpg}};%s\\end{tikzpicture}\\\\[2pt]\n"
               "\\raggedright\\scriptsize\\textbf{(%d) %s.} Concept \\emph{%s}; formula %s%s. Certified leaf decisions: %s. Answer \\textsc{%s}%s, gold \\textsc{%s}.\n\\end{minipage}\\hfill"
               % (0.48, wd, c["case"], ov, c["case"], c["class"].capitalize(), esc(c["concept"]), "\\texttt{" + esc(c["formula"]) + "}",
                  (", external names free: " + ", ".join(esc(e) for e in c["external"])) if c["external"] else "", dl, c["answer"].lower(), " (certified)" if c["certified"] else "", c["gold"].lower()))
open(f"{HERE}/cases.tex", "w").write("\n".join(tex) + "\n")
print(json.dumps([{k: v for k, v in c.items() if k != "boxes"} for c in out], indent=1)[:3000])
