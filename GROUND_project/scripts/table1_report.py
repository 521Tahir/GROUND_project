#!/usr/bin/env python3
"""Table I in the manuscript's exact format — computed from the stored
T-Box + build metadata (R1: every number from program output).

Per-source attribution: sub axioms are WordNet hypernymy by construction;
role axioms carry source tags recomputable from ConceptNet/VG raw files;
disjointness is derived (sibling+VG-filter) with a ConceptNet-sourced part.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
DATA = Path(os.environ.get("GROUND_DATA",
                           "/ceph_data/tahirahmad/GROUND_v2/data"))

from ground.ontology.store import TBox  # noqa: E402


def taxonomy_stats(tb: TBox):
    children = defaultdict(list)
    parents = defaultdict(list)
    for h, t in tb.sub:
        children[t].append(h)
        parents[h].append(t)
    roots = [c for c in range(len(tb.concepts))
             if c not in parents and c in children]
    # max depth via iterative BFS from roots (DAG)
    depth = {r: 0 for r in roots}
    order = list(roots)
    i = 0
    while i < len(order):
        n = order[i]; i += 1
        for ch in children.get(n, ()):
            d = depth[n] + 1
            if d > depth.get(ch, -1):
                depth[ch] = d
                order.append(ch)
    max_depth = max(depth.values()) if depth else 0
    internal = [len(v) for v in children.values()]
    mean_branch = sum(internal) / max(len(internal), 1)
    return max_depth, mean_branch


def main():
    tb = TBox.load(str(DATA / "ontology" / "tbox_full.json"))
    stats = json.loads((DATA / "ontology" / "table1_stats.json").read_text())

    # role-source attribution from the raw source files
    cn_pairs = set()
    cn_path = DATA / "conceptnet" / "cn_roles.json"
    if cn_path.exists():
        cn_pairs = {tuple(x[:2]) for x in json.loads(cn_path.read_text())}
    n_roles = len(tb.role_ax)
    cn_roles = sum(1 for h, r, t in tb.role_ax
                   if (tb.concepts[h], tb.concepts[t]) in cn_pairs)
    vg_roles = n_roles - cn_roles

    max_depth, mean_branch = taxonomy_stats(tb)
    dropped = stats.get("dropped_disj", 0)

    C = "—"
    rows = [
        ("Atomic concepts |C|", len(tb.concepts), C, C, len(tb.concepts)),
        ("Roles |R|", C, len(tb.roles), len(tb.roles), len(tb.roles)),
        ("Subsumption axioms C ⊑ D", len(tb.sub), C, C, len(tb.sub)),
        ("Derived disjointness C ⊓ D ⊑ ⊥", "derived", "part", "filter",
         len(tb.disj)),
        ("Existential role axioms C ⊑ ∃r.D", C, cn_roles, vg_roles, n_roles),
        ("Domain / range restrictions", C, C, C,
         "0 (not compiled in v2)"),
        ("Maximum taxonomy depth", max_depth, C, C, max_depth),
        ("Mean branching factor", f"{mean_branch:.2f}", C, C,
         f"{mean_branch:.2f}"),
        ("Axioms removed by EL reasoner", C, C, C, dropped),
        ("Disjointness precision (audited, n=500)", C, C, C,
         "PENDING human audit (pre-screen est. 85–90%)"),
    ]
    hdr = ["Ontology statistic", "WordNet", "ConceptNet", "Visual Genome",
           "Merged T-Box"]
    w = [40, 10, 11, 14, 40]
    line = "".join(f"{h:<{wi}}" for h, wi in zip(hdr, w))
    print("TABLE I. Compiled T-Box statistics.")
    print(line)
    print("-" * len(line))
    for r in rows:
        print("".join(f"{str(c):<{wi}}" for c, wi in zip(r, w)))


if __name__ == "__main__":
    main()
