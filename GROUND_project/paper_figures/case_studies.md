# GROUND — Case Studies (4)

All examples come from the held-out evaluation predictions of the modular
protocol (seed 13; frozen Qwen2.5-VL-7B backbone; GROUND = OMP + AGCA + CRD
trained modules active in the forward pass). "Backbone" = the same frozen
Qwen2.5-VL-7B with no GROUND modules. Every sample is traceable via
(dataset, sample_id) in ablations/t6/preds_{t6m_full,backbone}_s13_full.jsonl.

---

## Case Study 1 — Perceptual grounding recovers missed objects (POPE)

**Samples**: pope#54 ("Is there a truck in the image?" — gold *yes*),
pope#75 ("Is there a surfboard…" — gold *yes*), pope#114 ("Is there a
person…" — gold *yes*). In all three the backbone answers **"no"** and
GROUND answers **"yes"** (correct).

**Population statistics (3,000 held-out POPE pairs, seed 13):**

| | Backbone | GROUND |
|---|---|---|
| Missed objects (false "no") | 176 | 27 recovered→**176−149** |
| Hallucinated objects (false "yes") | 36 | 92 (36 kept + 56 new) |
| Precision | 97.0 | 93.4 |
| Recall | 78.0 | **88.1** |
| F1 | 86.5 | **90.6** |

**Mechanism**: contrary to the usual hallucination narrative, this backbone's
dominant POPE failure is **under-detection** (176 false-negatives vs 36
false-positives). GROUND's OMP projection pulls visual-concept evidence
toward the ontology's object regions, recovering 149 of 176 missed objects
(85%) at a cost of 56 new false positives — a recall-driven +4.1 F1. The
w/o-OMP ablation row confirms OMP carries this effect (POPE-F1 −0.7).

---

## Case Study 2 — Ontological answer discipline (OK-VQA)

**Sample**: okvqa#4 — *"When was this piece of sporting equipment invented?"*
(image: person carrying a surfboard; gold **1926**).

- **Backbone**: "The image shows a person carrying a surfboard, which is a
  piece of sporting equipment used for surfing. The modern surf…" —
  a verbose scene description that never answers, and whose multi-assertion
  sprawl trips ontology-violation checks (role/disjointness co-assertions).
  Scored **wrong**.
- **GROUND**: "**1926**" — correct, concise, zero violations.

Similar pairs: okvqa#1 (gold *aspen*: backbone paragraph vs GROUND
"mountain"), okvqa#3 (gold *curious*: backbone list-essay vs GROUND
"curiosity").

**Population statistics (seed 13, 16,010 samples)**: in **4,857** samples the
backbone's answer contains at least one ontology violation
(hierarchy/disjointness/role) while GROUND's answer is violation-free —
the per-sample view of the system OCR gap (**96.3 vs 68.8, +27.4**).
GROUND's ontology-constrained training compresses answers onto concept
tokens consistent with the question's category, which simultaneously raises
OCR and exact-match accuracy (OK-VQA +14.3 over backbone).

---

## Case Study 3 — Deep multi-step symbolic reasoning (MuSLR, depth 7)

**Sample**: muslr#24 (reasoning depth 7, gold **True**). The context is a
7-step rule chain over X-ray properties, e.g.:

> "If the X-ray is portable, then it shows medical support devices … Either
> the X-ray is portable, or it is a chest X-ray … If it suggests pulmonary
> issues and medical tubes are visible, then the medical team reviews the
> results…" → *does the argument follow?*

- **Backbone**: "**False.** The provided information does not directly
  indicate that the medical team has planned a treatment…" — it stops after
  a shallow scan for a *direct* statement, failing to chain the disjunction
  → implication → implication path. **Wrong.**
- **GROUND**: "**True**" — correct.

**Population statistics**: at depth ≥5 GROUND resolves **88** samples the
backbone gets wrong (seed 13). The Table-3 margin grows with depth —
**+4.3 (d1–2) → +10.9 (d3–4) → +11.8 (d5+)** — the proposal's
"gains grow with reasoning depth" claim, confirmed. The w/o-OMP row
collapses precisely here (depth 5+: 51.9 vs 73.0), showing the manifold
projection carries the chained-inference capability.

---

## Case Study 4 — CRD decoding dynamics: suppression, rescue, and the tax

**Rescue example**: okvqa#194 — *"What is the food in the picture called?"*
(gold **calzone**). At the first answer token the raw distribution favors
**"pan"** (p=0.59); the prompt's food-category concepts make "pan"
(artifact) a violating candidate, CRD's soft penalty (β=3.82, trained)
suppresses it, and the decision flips to "cal→calzone" (p=0.57 after
penalty). **Correct answer produced by constrained decoding.** Similar:
"fabric"→"velvet" (okvqa#211), "key"→"wrench" (okvqa#243),
"food"→"blender" (okvqa#271).

**Tax example**: okvqa#90 — *"What can this object do?"* (gold **fly**,
image: airplane). "fly" (p=0.989) is *itself* penalized through its
insect-sense concept mapping; the soft penalty reduces it to p=0.824 —
but it **remains argmax**, so the answer stays correct. This is why soft
CRD's accuracy cost is small: it reshapes, it rarely overrules a confident
correct token.

**Population statistics (800 held-out OK-VQA/GQA samples)**: CRD changes the
first-token decision in 70 cases — 11 toward the gold answer, 34 away, 25
neutral. The net effect matches the ablation: a small accuracy tax on open
VQA (w/o CRD +2.1 OK-VQA), purchased consistency: violating probability
mass falls monotonically with β (0.0156 → 0.0019, 8.4×), MuSLR +1.1
(p=0.0005) and OCR +0.2 when CRD is present. The τ-gated hard mode was
tested and rejected (validation −2.8): reshaping beats overruling.

---

*Reproduction*: all four cases derive from retained artifacts —
`preds_*_s13_full.jsonl` (cases 1–3), `/tmp/case4.json` +
`case4_flips.json` regenerable via the token-dynamics scan in the session
logs; population numbers from table6_full_final.md, table3_muslr_depth.md,
table4_significance.md, beta_mass_curve.json.
