#!/usr/bin/env python3
"""E09 (Table IX): coverage-subset and corruption variants of the training
T-Box. Coverage p keeps a stratified p-fraction of each axiom family;
corruption q rewires q of sub+disj endpoints to random concepts (degree
structure preserved on the kept side). Holdout (tbox_held) is NEVER touched
— OCR-held stays comparable across all variants.

  python scripts/make_tbox_subsets.py
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ground.ontology.store import TBox  # noqa: E402

DATA = Path(os.environ.get("GROUND_DATA",
                           "/ceph_data/tahirahmad/GROUND_v2/data"))
SRC = Path(os.environ.get("GROUND_TBOX_DIR", str(DATA / "ontology")))   # v2.3: $GROUND_DATA/ontology_v23c
OUT = SRC / "e09"


def subset(tb: TBox, p: float, rng: random.Random) -> TBox:
    def keep(lst):
        k = max(1, int(len(lst) * p))
        return rng.sample(lst, k)
    return TBox(tb.concepts, tb.roles, sorted(keep(tb.sub)),
                sorted(keep(tb.disj)), sorted(keep(tb.role_ax)),
                tb.subtree_of, {**tb.meta, "e09_coverage": p})


def corrupt(tb: TBox, q: float, rng: random.Random) -> TBox:
    n = len(tb.concepts)
    def rewire(lst, slots):
        # slots: which row positions hold CONCEPT ids (the role slot of a
        # role axiom must never be rewired to a concept id)
        out = []
        for row in lst:
            if rng.random() < q:
                row = list(row)
                row[rng.choice(slots)] = rng.randrange(n)
            out.append(tuple(row))
        return sorted(set(out))
    return TBox(tb.concepts, tb.roles, rewire(tb.sub, [0, 1]),
                rewire(tb.disj, [0, 1]), rewire(tb.role_ax, [0, 2]),
                tb.subtree_of, {**tb.meta, "e09_corruption": q})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tb = TBox.load(str(SRC / "tbox_train.json"))
    rng = random.Random(0)
    made = []
    for p in (0.25, 0.50, 0.75):
        t = subset(tb, p, rng)
        f = OUT / f"tbox_cov{int(p*100)}.json"
        t.save(str(f)); made.append((f.name, len(t.sub), len(t.disj)))
    for q in (0.10, 0.20):
        t = corrupt(tb, q, rng)
        f = OUT / f"tbox_cor{int(q*100)}.json"
        t.save(str(f)); made.append((f.name, len(t.sub), len(t.disj)))
    for name, ns, nd in made:
        print(f"{name}: sub={ns} disj={nd}")


if __name__ == "__main__":
    main()
