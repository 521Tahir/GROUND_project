"""Harness fix 2026-10-17 (v4_prompts.definitions, link=True): renamed PartialMix-H scene concepts whose natural-language rule does not
contain the concept key were never linked to the displayed name, so text-based baselines were asked about a name no definition mentions.
This tool finds, for every completed baseline output file, the rows whose prompt text differs between the earlier text (link=False) and the
fixed text (link=True). For each affected file it moves the original to outputs/superseded_namelink_20261017/ (never edited), writes a new
file containing the unaffected rows copied verbatim (their prompts are byte-identical under the fix), and records a manifest. Re-submitting
the original job (same environment) then resumes and generates only the affected rows with the fixed prompt.
Panel files (panel_<model>.jsonl, keyed by item_id) use the regenerated annotation items.json vs the superseded copy.
Usage: python v4_namelink_patch.py [--apply] [files...]   (default: dry run over all incontext_* and reason* outputs)"""
import glob, hashlib, json, os, random, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import v4_prompts as VP
W = os.environ.get("VNEXT_W", "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z")
OV = f"{W}/ontocontrol/v4"; OUTD = f"{OV}/outputs"; SUP = f"{OUTD}/superseded_namelink_20261017"
J = json.load(open(f"{OV}/images.json")); LB = json.load(open(f"{OV}/labels.json"))
CALFIT = {i for i in J["dev"] if int(hashlib.sha1(f"v4cal|{i}".encode()).hexdigest(), 16) % 2 == 0}
ON = {}
def onto(b):
    if b not in ON: ON[b] = json.load(open(f"{OV}/ontology_{'partialmix_h' if b == 'partialmix_w' else b}.json"))
    return ON[b]
def disp_name(q): return q.get("name") or q["category"]
def defs(b, q, link):
    O = onto(b); o, names = O["ontology"], O.get("names", {})
    if q["category"] not in o: return None
    return " ".join(VP.definitions(o, {**names, q["category"]: [disp_name(q)]}, q["category"], link=link)[1])
def demos(b, link):   # the demonstration text of oc_v4_incontext_hf.demos / oc_v4_incontext_vllm.demos
    Q = [json.loads(l) for l in open(f"{OV}/dev_{b}.jsonl")]; Q = [q for q in Q if q["image_id"] in CALFIT]; r = random.Random(f"v4demo|{b}"); r.shuffle(Q); out = []
    key = (lambda q: q.get("gold3_world") or q.get("gold3")) if b == "partialmix_w" else (lambda q: q.get("gold3") or ("YES" if q.get("gold") else "NO"))
    for st in ("YES", "NO", "UNKNOWN"):
        q = next((x for x in Q if key(x) == st), None)
        if q is None: continue
        out.append((defs(b, q, link), q["image_id"], q["category"], st))
    return out
def affected(path):
    name, b = os.path.basename(path)[:-6].split("__"); variant = name.split("_")[-1] if name.startswith(("incontext_", "vl32b_")) else "reason"
    if variant == "B0": return name, b, set(), False
    Q = [json.loads(l) for sp in ("dev", "test") if os.path.exists(f"{OV}/{sp}_{b}.jsonl") for l in open(f"{OV}/{sp}_{b}.jsonl")]
    demo_changed = variant == "B1f" and demos(b, True) != demos(b, False)
    A = {(q["image_id"], q["category"]) for q in Q if demo_changed or defs(b, q, True) != defs(b, q, False)}
    return name, b, A, demo_changed
ANN = "/home/tahirahmad/GROUND_project/GROUND_V4/benchmarks_v4/annotation"
def affected_panel():   # panel_*.jsonl rows are keyed by item_id; affected = items whose definitions text changed in the regenerated items.json
    old = {it["item_id"]: it for it in json.load(open(f"{ANN}/superseded_namelink_20261017/items.json"))}
    new = {it["item_id"]: it for it in json.load(open(f"{ANN}/items.json"))}
    assert old.keys() == new.keys(); return {k for k in new if new[k] != old[k]}
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def main():
    apply = "--apply" in sys.argv; files = [a for a in sys.argv[1:] if not a.startswith("--")]
    files = files or sorted(p for p in glob.glob(f"{OUTD}/incontext_*__*.jsonl") + glob.glob(f"{OUTD}/vl32b_*__*.jsonl") + glob.glob(f"{OUTD}/reason*__*.jsonl")
                            if "_smoke" not in p)
    man = []
    for p in files:
        if os.path.basename(p).startswith("panel_"):
            A, dch = affected_panel(), False; rows = [l for l in open(p) if l.strip()]; keep = [l for l in rows if json.loads(l)["item_id"] not in A]
        else:
            name, b, A, dch = affected(p)
            rows = [l for l in open(p) if l.strip()]; keep = [l for l in rows if (json.loads(l)["image_id"], json.loads(l)["category"]) not in A]
        print(f"{os.path.basename(p)}: rows {len(rows)} affected {len(rows) - len(keep)}{' (demonstrations changed)' if dch else ''}")
        if not apply or len(keep) == len(rows): continue
        os.makedirs(SUP, exist_ok=True); dst = f"{SUP}/{os.path.basename(p)}"
        assert not os.path.exists(dst), f"{dst} exists"
        old = sha(p); shutil.move(p, dst)
        with open(p, "w") as fh: fh.writelines(keep)
        man.append({"file": os.path.basename(p), "superseded": dst, "sha256_superseded": old, "sha256_seed": sha(p), "rows_superseded": len(rows),
                    "rows_kept": len(keep), "rows_to_regenerate": len(rows) - len(keep), "demonstrations_changed": dch})
    if apply and man:
        mp = f"{SUP}/manifest.json"; prev = json.load(open(mp)) if os.path.exists(mp) else []
        json.dump(prev + man, open(mp, "w"), indent=1); print("manifest:", mp)
if __name__ == "__main__": main()
