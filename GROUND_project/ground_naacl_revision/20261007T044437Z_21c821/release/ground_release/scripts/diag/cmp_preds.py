"""Compare predictions.jsonl of two run dirs (harness or captions): count differing outputs.
Used as the equivalence evidence for inference-path changes (METHODOLOGY 4.2.3 fast path).

  python scripts/diag/cmp_preds.py <run_dir_a> <run_dir_b> [--out report.json]
"""
import argparse, json
ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--out")
args = ap.parse_args()
def load(p):
    out = {}
    for l in open(p + "/predictions.jsonl"):
        r = json.loads(l); out[r.get("id", r.get("image_id"))] = r.get("prediction", r.get("caption", ""))
    return out
A, B = load(args.a), load(args.b); ids = sorted(set(A) & set(B), key=str)
diff = [i for i in ids if A[i].strip() != B[i].strip()]
rep = {"a": args.a, "b": args.b, "common": len(ids), "differing": len(diff),
       "examples": [{"id": i, "a": A[i][:200], "b": B[i][:200]} for i in diff[:10]]}
print(f"common={len(ids)} differing={len(diff)} ({100*len(diff)/max(len(ids),1):.1f}%)")
for e in rep["examples"][:5]:
    print(" id", e["id"], "| A:", e["a"][:80].replace("\n", " "), "| B:", e["b"][:80].replace("\n", " "))
if args.out:
    json.dump(rep, open(args.out, "w"), indent=1)
