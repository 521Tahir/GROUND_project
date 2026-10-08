"""Round table: every variant in results/<exp>/ vs the reference variant (orig_reset1) and vs the backbone / no-S-CRD runs on the
SAME images; image-clustered paired bootstrap (2000) for CHAIR_s/CHAIR_i/object P/R/F1; intervention statistics; declared margins.
usage: python r_round_table.py --exp R1_pilot --ref R1_orig_reset1_s0 [--p3 P3_scrd_trace]"""
import argparse, glob, json, os, sys, statistics as st
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.recovery.common import OUT
from scripts.recovery.r_stats import paired_bootstrap, caption_metrics, load_caption_rows
ap = argparse.ArgumentParser(); ap.add_argument("--exp", default="R1_pilot"); ap.add_argument("--ref", default="R1_orig_reset1_s0"); ap.add_argument("--p3", default="P3_scrd_trace"); ap.add_argument("--out", default=None); a = ap.parse_args()
proto = json.load(open(OUT / "development_protocol.json")); M = proto["non_inferiority_margins_fixed_before_results"]
def rows_of(exp, var):
    p = OUT / "results" / exp / var / "trace.jsonl"; return load_caption_rows(p) if p.exists() else None
def istats(exp, var):
    p = OUT / "results" / exp / var / "trace.jsonl"
    if not p.exists(): return {}
    rs = [json.loads(l) for l in open(p)]; ev = [r["n_events"] for r in rs]; v2 = [r.get("v2_stats") or {} for r in rs]
    agg = {k: sum(v.get(k, 0) for v in v2) for k in ("candidates", "penalised", "abstain_no_entity", "abstain_link_gate", "abstain_both_supported", "prefix_min_reduced", "capped_step", "capped_cumulative", "dedup_skipped", "total_penalty")} if any(v2) else {}
    return {"events_per_caption": st.mean(ev), "captions_with_any_penalty": sum(1 for e in ev if e > 0) / len(ev), **({f"v2_{k}_per_caption": v / len(rs) for k, v in agg.items()} if agg else {})}
ref = rows_of(a.exp, a.ref); bb = rows_of(a.p3, "backbone_qwen"); nos = rows_of(a.p3, "noscrd_s0"); dep0 = rows_of(a.p3, "deployed_configB_s0")
table = []
for d in sorted(glob.glob(str(OUT / "results" / a.exp / "*" / "trace.jsonl"))):
    var = d.split("/")[-2]; rows = load_caption_rows(d); point = caption_metrics([r for v in rows.values() for r in v])
    rec = {"variant": var, "n_images": len(rows), **{k: round(v, 4) for k, v in point.items()}, **{k: round(v, 3) for k, v in istats(a.exp, var).items()}}
    for name, other in (("vs_ref", ref), ("vs_backbone", bb), ("vs_noscrd", nos), ("vs_deployed_reset0", dep0)):
        if other is None or var == a.ref and name == "vs_ref": continue
        bs = paired_bootstrap(other, rows, caption_metrics)
        for k in ("chair_s", "chair_i", "object_recall", "object_f1", "object_precision"):
            rec[f"{name}_d_{k}"] = f"{bs[k]['delta_b_minus_a']*100:+.2f} [{bs[k]['ci95'][0]*100:+.2f},{bs[k]['ci95'][1]*100:+.2f}]"
        if name == "vs_backbone":
            rec["gate_recall_vs_backbone(-2pp)"] = bs["object_recall"]["ci95"][1] * 100 > -2.0 and bs["object_recall"]["delta_b_minus_a"] * 100 > -2.0
            rec["gate_f1_vs_backbone(-1pp)"] = bs["object_f1"]["delta_b_minus_a"] * 100 > -1.0
            rec["chair_i_lower_than_backbone_sig"] = bs["chair_i"]["sig"] and bs["chair_i"]["delta_b_minus_a"] < 0
    table.append(rec)
out = a.out or str(OUT / "results" / a.exp / "ROUND_TABLE.json"); json.dump({"margins": M, "rows": table}, open(out, "w"), indent=1)
cols = ["variant", "n_images", "chair_s", "chair_i", "object_precision", "object_recall", "object_f1", "words", "events_per_caption"]
print("\t".join(cols))
for r in table: print("\t".join(str(r.get(c, "")) for c in cols))
for r in table:
    print(r["variant"], {k: v for k, v in r.items() if k.startswith("vs_") or k.startswith("gate") or k.startswith("chair_i_lower")})
