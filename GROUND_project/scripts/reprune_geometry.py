"""Re-run stage-1 pruning on a saved geometry with the current pruning rule
(v2.3 protects benchmark ancestor chains). Rewrites tbox_train_pruned.json and
stage1_metrics.json (final fidelity recomputed); the geometry is untouched.

usage: python scripts/reprune_geometry.py --geometry $GROUND_CKPT/geometry_v23_s0 --tbox .../tbox_train.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
from pathlib import Path
from ground.ontology.store import TBox
from ground.geometry.fidelity import geometric_fidelity
from ground.geometry.manifold import ProductManifoldOntology
from ground.train.stage1_geometry import prune_tbox

ap = argparse.ArgumentParser(); ap.add_argument("--geometry", required=True); ap.add_argument("--tbox", required=True)
ap.add_argument("--prune-cap", type=float, default=0.05); args = ap.parse_args()
out = Path(args.geometry); dev = "cuda:0" if torch.cuda.is_available() else "cpu"
tb = TBox.load(args.tbox)
blob = torch.load(out / "geometry.pt", map_location="cpu")
m = ProductManifoldOntology(blob["n_concepts"], blob["n_roles"], d_e=blob["d"], d_h=blob["d"], n_subtrees=32,
                            subtree_of=torch.tensor(blob["subtree_of"], dtype=torch.long))
m.load_state_dict(blob["state_dict"]); m = m.to(dev)
ax = {k: v.to(dev) for k, v in tb.tensors().items()}
tb_pruned, pruned = prune_tbox(m, tb, ax, args.prune_cap, args.tbox)
ax_p = {k: v.to(dev) for k, v in tb_pruned.tensors().items()}
fid = geometric_fidelity(m, ax_p)
tb_pruned.save(out / "tbox_train_pruned.json")
mp = out / "stage1_metrics.json"; meta = json.load(open(mp)) if mp.exists() else {}
meta.update({"fidelity_final": fid["overall"], "fid_detail": fid, "pruned": pruned,
             "gate_passed": fid["overall"] >= 0.95, "repruned": True})
mp.write_text(json.dumps(meta, indent=1))
print(json.dumps({"fidelity_final": fid["overall"], "fid_detail": fid, "pruned": pruned, "gate_passed": meta["gate_passed"]}, indent=1))
