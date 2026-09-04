"""Geometric fidelity — METHODOLOGY §7 precondition for the certificate.

Fidelity = fraction of compiled T-Box axioms EXACTLY satisfied by the trained
geometry (containment for ⊑, empty intersection for ⊥, translated containment
for roles). Stage 2 is hard-gated at fidelity >= 0.95.
"""
from __future__ import annotations

from typing import Dict

import torch

from . import boxes
from .manifold import ProductManifoldOntology


@torch.no_grad()
def geometric_fidelity(m: ProductManifoldOntology,
                       axioms: Dict[str, torch.Tensor],
                       atol: float = 1e-4) -> Dict[str, float]:
    """axioms: {'sub': [n,2], 'disj': [n,2], 'role': [n,3]} id tensors.

    Returns per-family exact-satisfaction rates and the overall fidelity.
    """
    out, n_tot, n_ok = {}, 0, 0
    cen, off = m.cen, m.off
    if "sub" in axioms and len(axioms["sub"]):
        h, t = axioms["sub"][:, 0], axioms["sub"][:, 1]
        ok = boxes.box_contains(cen[h], off[h], cen[t], off[t], atol=atol)
        out["sub"] = float(ok.float().mean())
        n_tot += len(ok); n_ok += int(ok.sum())
    if "disj" in axioms and len(axioms["disj"]):
        h, t = axioms["disj"][:, 0], axioms["disj"][:, 1]
        ok = boxes.boxes_strictly_disjoint(cen[h], off[h], cen[t], off[t])
        out["disj"] = float(ok.float().mean())
        n_tot += len(ok); n_ok += int(ok.sum())
    if "role" in axioms and len(axioms["role"]):
        h, r, t = axioms["role"][:, 0], axioms["role"][:, 1], axioms["role"][:, 2]
        ok = boxes.box_contains(cen[h] + m.role_bump[r], off[h],
                                cen[t], off[t], atol=atol)
        out["role"] = float(ok.float().mean())
        n_tot += len(ok); n_ok += int(ok.sum())
    out["overall"] = n_ok / max(n_tot, 1)
    return out
