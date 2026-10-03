"""G06 — machine-readable audit of the records behind Figures 3 (S-CRD trace, E49) and 7 (POPE analysis rows, E24).
For every record set found it reports: run id, git SHA, start time, conflict definition in force (legacy sum vs
Eq. 7 max), the field names present, value ranges, the number of raw values outside [0,1], and for v4.2.6 records
whether weighted = weight × raw and total = visual + weighted hold (|Δ| ≤ 1e-6). Output: reports/G06_record_audit.json."""
import glob, json, os
from pathlib import Path
R = Path(os.environ["GROUND_RESULTS"]); TOL = 1e-6; out = {"tolerance": TOL, "records": []}

def man(d):
    try: m = json.load(open(Path(d) / "metrics.json"))["manifest"]
    except Exception: return {}
    return {"run_id": m.get("run_id"), "git_sha": (m.get("git") or {}).get("sha"), "dirty": (m.get("git") or {}).get("dirty"), "started": m.get("started")}

for d in sorted(glob.glob(str(R / "E49" / "*scrd_trace*"))) + sorted(glob.glob(str(R / "E49" / "_superseded*" / "*scrd_trace*"))):
    p = Path(d) / "trace.jsonl"
    if not p.exists(): continue
    ev = [e for l in open(p) for e in json.loads(l)["events"]]
    rec = {"figure": 3, "dir": d, **man(d), "n_events": len(ev), "fields": sorted({k for e in ev[:50] for k in e})}
    if ev and "raw_conflict" in ev[0]:
        raw = [e["raw_conflict"] for e in ev]; rec.update(definition="Eq. 7 max (v4.2.6)", raw_min=min(raw), raw_max=max(raw), raw_out_of_range=sum(not (0 <= v <= 1) for v in raw),
            weighted_mismatch=sum(abs(e["weighted_conflict_penalty"] - e["conflict_weight"] * e["raw_conflict"]) > TOL for e in ev),
            total_mismatch=sum(abs(e["total_decoding_penalty"] - (e["visual_penalty"] + e["weighted_conflict_penalty"])) > TOL for e in ev),
            legacy_mass_max=max(e.get("legacy_conflict_mass", 0) for e in ev), weighted_max=max(e["weighted_conflict_penalty"] for e in ev), total_max=max(e["total_decoding_penalty"] for e in ev))
    else:
        c = [e["conflict"] for e in ev]; rec.update(definition="LEGACY summed evidence mass (v<=4.2.5): NOT Eq. 7", conflict_min=min(c), conflict_max=max(c), conflict_gt1=sum(v > 1 for v in c), pen_max=max(e["pen"] for e in ev),
            displayed_as="'conflict' in the original Figure 3 annotations = this summed mass; 'penalty' = gamma_v*[tau-e]_+ + gamma_O*mass")
    out["records"].append(rec)
for d in sorted(glob.glob(str(R / "E24" / "*pope_analysis*"))) + sorted(glob.glob(str(R / "E24" / "_superseded*" / "*pope_analysis*"))):
    p = Path(d) / "rows.jsonl"
    if not p.exists(): continue
    rows = [json.loads(l) for l in open(p)]; ents = [c for r in rows for c in r.get("disjoint_conflicts", [])]
    rec = {"figure": 7, "dir": d, **man(d), "n_rows": len(rows), "n_conflict_entries": len(ents), "fields": sorted({k for c in ents[:50] for k in c})}
    if ents and "raw_conflict" in ents[0]:
        raw = [c["raw_conflict"] for c in ents]; rec.update(definition="Eq. 7 max (v4.2.6)", raw_min=min(raw), raw_max=max(raw), raw_out_of_range=sum(not (0 <= v <= 1) for v in raw),
            legacy_mass_max=max(c["legacy_conflict_mass"] for c in ents), sources={s: sum(c["source"] == s for c in ents) for s in ("evidence", "assertion")},
            claim_weighted_mismatch=sum(abs((r.get("claim_weighted_conflict") or 0) - (r.get("claim_lambda") or 0) * (r.get("claim_raw_conflict") or 0)) > TOL for r in rows if r.get("claim_lambda") is not None))
    elif ents:
        c = [x["conflict"] for x in ents]; rec.update(definition="LEGACY summed evidence mass (v<=4.2.5): NOT Eq. 7", conflict_min=min(c), conflict_max=max(c), conflict_gt1=sum(v > 1 for v in c),
            displayed_as="'conflict mass' in the original Figure 7 annotations = this summed mass")
    out["records"].append(rec)
Path("reports").mkdir(exist_ok=True); json.dump(out, open("reports/G06_record_audit.json", "w"), indent=1)
for r in out["records"]: print(r["dir"].split("/results/")[-1], "|", r.get("definition"), "|", {k: r[k] for k in r if k.endswith(("_min", "_max", "_gt1", "out_of_range", "mismatch"))})
