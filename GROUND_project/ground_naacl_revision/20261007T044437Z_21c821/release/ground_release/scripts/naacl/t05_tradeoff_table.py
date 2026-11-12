"""E5 — hallucination vs information coverage from the SAVED captions (E42 + E42b records; COCO val2014 n=500;
mean ± SD over runs). CHAIR from the caption runs' own metrics. Automated COCO-gold metrics only; COCO annotations
are incomplete, so 'unsupported' means 'not in the 80-class gold set', not 'false'."""
import json, glob, os, statistics as st, csv, time
from pathlib import Path
RUN_ROOT = Path(os.environ["RUN_ROOT"]); R = Path(os.environ["GROUND_RESULTS"])
ROWS = [("Qwen2.5-VL-7B (frozen)", "qwen2_5_vl_7b"), ("VCD", "vcd"), ("OPERA", "opera"), ("SPIN", "spin"), ("MR-MKG", "mrmkg"), ("KG/Ontology-RAG", "kg_rag"), ("Post-hoc DL verifier", "posthoc_verifier"), ("ASD/AOD", "aod"), ("VTI", "vti"),
        ("GROUND deployed v4.2.7 config B (gx23c8)", "ground_gx23c8"), ("  oracle concept support (E6, captions)", "ground_gx23c8_oracle_concepts"), ("  oracle ABox (E6, captions)", "ground_gx23c8_oracle_abox"), ("  oracle concepts + ABox (E6)", "ground_gx23c8_oracle_both"),
        ("LLaVA-1.5-7B frozen", "llava_1_5_7b"), ("LLaVA-1.5 + GROUND legacy (E06)", "ground_llava_gx23"), ("LLaVA-1.5 + GROUND config B v4.2.7 (E9)", "ground_llava_gx23c8"), ("GROUND-X v2.3 legacy (gx23)", "ground_gx23"), ("  w/o S-CRD (v4.2.5)", "ground_gx23_noscrd"), ("  shuffled ontology", "ground_gx23_shuffled"), ("  no T-Box (E29)", "ground_gx23_notbox"), ("  LoRA-only (E35)", "ground_e35_lora_only"), ("  write-back (E35)", "ground_e35_writeback"), ("  oracle ABox (E37)", "ground_gx23_oracle_abox")]
def recs(method):
    out = {}
    for exp in ("E42", "E42b"):
        for f in glob.glob(str(R / exp / f"{exp}_{method}_tradeoff_n500_s*" / "metrics.json")):
            d = json.load(open(f)); out.setdefault(d["manifest"]["seed"], (d["metrics"], f, d["manifest"].get("source_run")))
    return out
def chair(method):
    out = {}
    for f in glob.glob(str(R / "*" / f"*_{method}_captions_n500_s*" / "metrics.json")):
        if any(t in f for t in ("_superseded", "SMOKE", "DIAG", "_dev")): continue
        d = json.load(open(f))
        if d["manifest"]["model"] != method: continue
        out.setdefault(d["manifest"]["seed"], (d["metrics"].get("chair_s"), d["metrics"].get("chair_i")))
    return out
def ms(v): return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, len(v))
table, records = [], []
for label, m in ROWS:
    rr = recs(m); ch = chair(m)
    if not rr: table.append({"method": label, "key": m, "n": 0}); continue
    g = lambda k, sc=1: ms([x[0][k] * sc for x in rr.values()])
    row = {"method": label, "key": m, "n": len(rr), "chair_s": ms([100 * v[0] for v in ch.values() if v[0] is not None]) if ch else None, "chair_i": ms([100 * v[1] for v in ch.values() if v[1] is not None]) if ch else None,
           "words": g("words_per_caption"), "mentions": g("object_mentions_per_caption"), "correct_per_cap": g("correct_objects_per_caption"), "precision": g("object_precision", 100), "recall": g("object_recall", 100), "f1": g("object_f1", 100), "refusal": g("refusal_rate", 100),
           "sources": [x[1] for x in rr.values()]}
    table.append(row)
    for s, (mm, f, src) in rr.items():
        for k in ("object_precision", "object_recall", "object_f1", "words_per_caption", "object_mentions_per_caption", "correct_objects_per_caption", "refusal_rate"):
            records.append({"experiment": "E5", "variant": m, "seed": s, "metric": k, "value": mm[k], "n": 500, "source": f, "caption_run": src})
def f(t, nd=1): return "n/a" if t is None else f"{t[0]:.{nd}f}±{t[1]:.{nd}f}({t[2]})"
hdr = f"{'Method':44s}{'CHAIR_s↓':>14s}{'CHAIR_i↓':>14s}{'words':>14s}{'obj mentions':>14s}{'correct/cap':>14s}{'obj P↑':>14s}{'obj R↑':>14s}{'obj F1':>14s}{'refusal%':>12s}"
lines = [hdr]
for r in table:
    if r["n"] == 0: lines.append(f"{r['method']:44s}{'no record':>14s}"); continue
    lines.append(f"{r['method']:44s}{f(r['chair_s']):>14s}{f(r['chair_i']):>14s}{f(r['words']):>14s}{f(r['mentions'],2):>14s}{f(r['correct_per_cap'],2):>14s}{f(r['precision']):>14s}{f(r['recall']):>14s}{f(r['f1']):>14s}{f(r['refusal']):>12s}")
txt = "\n".join(lines); print(txt)
exp = RUN_ROOT / "experiments" / "E5_coverage"; exp.mkdir(parents=True, exist_ok=True); tb = RUN_ROOT / "tables" / "tableE5"; tb.mkdir(parents=True, exist_ok=True)
json.dump({"rows": table, "note": __doc__, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(exp / "metrics.json", "w"), indent=1, default=str)
with open(exp / "metrics.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(records[0].keys())); w.writeheader(); w.writerows(records)
(exp / "results.md").write_text("# E5 — hallucination vs coverage (saved captions)\n\n```\n" + txt + "\n```\n\nAutomated COCO-gold metrics; independently audited visual support = HUMAN_REVIEW_REQUIRED (packet annotations/packets/human_eval_pack_200).\n")
(tb / "table.md").write_text("```\n" + txt + "\n```\n"); json.dump({"sources": sorted({s for r in table for s in r.get("sources", [])})}, open(tb / "provenance.json", "w"), indent=1)
