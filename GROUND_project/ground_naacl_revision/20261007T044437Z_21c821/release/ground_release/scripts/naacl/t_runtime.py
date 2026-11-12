"""Runtime table (paper Fig. 5 data): E11 (idle A6000, v4.2.5-era runs) + E11b (deployed v4.2.7 config A, eta=0 and eta=1;
cards possibly shared with foreign tenants -> upper bounds). Mean ± SD over repeats; per-run GPU and co-tenancy recorded."""
import glob, json, os, statistics as st, csv, time
from pathlib import Path
RUN_ROOT = Path(os.environ["RUN_ROOT"]); R = Path(os.environ["GROUND_RESULTS"])
ROWS = [("Qwen2.5-VL-7B (backbone)", "E11", "qwen2_5_vl_7b_r*"), ("GROUND deployed (η=0 fast path, v4.2.5 run)", "E11", "ground_gx23_fastpath2_r*"), ("GROUND earlier implementation (zero step computed)", "E11", "ground_gx23"),
        ("VCD", "E11", "vcd_r*"), ("OPERA", "E11", "opera_r*"), ("SPIN", "E11", "spin_r*"), ("Post-hoc verifier", "E11", "posthoc_verifier_r*"),
        ("GROUND deployed v4.2.7 config A, η=0 (E11b)", "E11b", "ground_gx23s_eta0_r*"), ("GROUND v4.2.7 config A, POES η×1 (E11b)", "E11b", "ground_gx23s_eta1_r*"),
        ("LLaVA-1.5-7B backbone (E11b)", "E11b", "llava_1_5_7b_r*"), ("LLaVA-1.5 + GROUND config A, η=0 (E11b)", "E11b", "ground_llava_gx23s_r*")]
KEYS = [("decode_ms_per_tok", "ms/token ↓"), ("tokens_per_s", "tokens/s ↑"), ("prefill_ms", "prefill ms ↓"), ("peak_mem_gb", "peak GB ↓")]
def ms(v): return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, len(v)) if v else None
table, recs = [], []
for label, exp, pat in ROWS:
    fs = sorted(glob.glob(str(R / exp / f"{exp}_{pat}_cost_n20_s0" / "metrics.json"))); row = {"method": label, "n_repeats": len(fs), "gpus": []}
    vals = {k: [] for k, _ in KEYS}
    for f in fs:
        d = json.load(open(f)); m = d["metrics"]; row["gpus"].append(d["manifest"].get("gpu"))
        for k, _ in KEYS:
            if k in m: vals[k].append(m[k]); recs.append({"experiment": "RUNTIME", "variant": label, "run": Path(f).parent.name, "metric": k, "value": m[k], "gpu": d["manifest"].get("gpu"), "source": f})
    for k, _ in KEYS: row[k] = ms(vals[k])
    table.append(row)
f_ = lambda t, nd=1: "n/a" if t is None else f"{t[0]:.{nd}f}±{t[1]:.{nd}f}({t[2]})"
lines = [f"{'Method':58s}" + "".join(f"{n:>16s}" for _, n in KEYS) + f"{'GPUs':>12s}"]
for r in table: lines.append(f"{r['method']:58s}" + "".join(f"{f_(r[k]):>16s}" for k, _ in KEYS) + f"{','.join(str(g) for g in r['gpus']):>12s}")
txt = "\n".join(lines); print(txt)
out = RUN_ROOT / "tables" / "table_runtime"; out.mkdir(parents=True, exist_ok=True); (out / "table.md").write_text("```\n" + txt + "\n```\n\nBatch 1, 20 COCO images, 256 new tokens, bf16 backbone, fp32 geometry, GPU-synchronised timing; E11 on an idle A6000; E11b cards may be shared with other users' processes (upper bounds).\n")
json.dump({"rows": table}, open(out / "table.json", "w"), indent=1, default=str); json.dump({"sources": [r["source"] for r in recs]}, open(out / "provenance.json", "w"), indent=1)
if recs:
    with open(out / "table.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)
