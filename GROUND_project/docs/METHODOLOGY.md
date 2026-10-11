# GROUND — Methodology Specification

**Version:** 4.2.8-rc1 (candidate; V2 recovery 2026-10-08 — DEV-selected, confirmation pending); **deployed release = 4.2.7** (see §E for code-verified errata); doc revision 2026-10-11 adds §11 GROUND-ONTO
**Status:** authoritative. Code follows this document; when they diverge, run `/sync-methodology`.
**Update rule (CLAUDE.md R5):** any commit that changes what the model *does* — a loss, an
equation, a module's behaviour, a default hyperparameter — must update this file in the same
commit, bump the version, and add a Changelog entry. Semantic versioning:

- **major** — a module is added, removed, or fundamentally redefined
- **minor** — an equation or loss changes form
- **patch** — a default value, threshold, or clarification changes

---

## 1. Notation

| Symbol | Meaning |
|---|---|
| `O = (T, A)` | ontology: T-Box (terminology) and A-Box (assertions) |
| `C, D` | atomic concepts; `r` a role |
| `B(C) = (cen, off)` | Euclidean box: centre and non-negative half-extent |
| `L_C, U_C` | box corners, `cen ∓ off` |
| `u_C ∈ D^{d_H}_{c}` | hyperbolic embedding, Poincaré ball of curvature `−c` |
| `h_t` | decoder hidden state at step `t` |
| `r_t` | top-`k` concept routing distribution over the ontology |
| `p_j` | top-`m` concept posterior of visual token `j` |
| `ξ_t = (x_t, z_t)` | projection of `h_t` into the product manifold |
| `φ(C) ∈ R^r` | rank-`r` concept signature |
| `m` | certificate margin |

---

## 1′. Image ABox and the local ontology (v4.0, ADR-005 §1)

A region-concept router `q(C | v_i)` (E18) on the frozen backbone's visual-token
states at a DEV-selected layer L_r labels every merged visual cell. Trained on
COCO-train instance boxes with hierarchy-aware targets — the covering concept and
all its `⊑*` ancestors positive, its closed-disjoint concepts hard negatives, null for
background — as a LAR-style head (anchor + rank-r delta + bias on the z-scored lens).
At prefill:

    entities  e_k  = 4-connected cells sharing a top concept with q ≥ τ_e (≥ 2 cells)
    q(C | e_k)     = mean posterior over the entity's cells, hierarchy-lifted
                     (q(D|e) ≥ q(C|e) for D ⊒* C)
    A_I            = { C(e_k) } ∪ { left_of / above / near (e_k, e_l) }
    T_I            = ⊑*-closure of the asserted concepts ∪ their closed-disjoint sets
    ê(C)           = max_k q(C | e_k),   ê(C, e_k) = q(C | e_k)             (Eq. 20′)

Every downstream product is indexed by T_I (K_local ≈ 10²–10³), never by the 30k
vocabulary. `ground/modules/abox.py`; τ_e from DEV.

## 2. Ontology construction

Sources: **WordNet** (taxonomic spine), **Visual Genome** (visually realizable concepts,
role signatures), **ConceptNet** (relational breadth, disjointness candidates).

Axiom forms: `C ⊑ D`, `C ⊓ D ⊑ ⊥`, `C ⊑ ∃r.D`, `∃r.⊤ ⊑ C` (domain), `⊤ ⊑ ∀r.D` (range).

**Disjointness derivation.** No source states disjointness explicitly. Candidates are
sibling concepts under a shared parent whose Visual Genome co-occurrence *within a single
object instance* falls below threshold `θ_dj`. This is the least reliable axiom class in the
system and directly bounds what the constraints can achieve. A 500-pair manual audit
measures its precision; report the number in Table I. If precision is below ~0.9, raise
`θ_dj` and re-audit before training — a wrong disjointness axiom actively harms the model.

**Normalization and validation.** Convert to EL++ normal form; run an OWL-EL reasoner; drop
axioms participating in a detected inconsistency; report the count.

**Holdout (rule: created before any training touches the ontology).** Stratified 20% of
axioms — including *entire* disjointness families and role signatures, not a random scatter —
is withheld from every stage: geometry fitting, routing, gating, decoding, and the training
T-Box. It is used only to compute `OCR-held`. A random per-axiom holdout would leak through
transitive closure and is not acceptable.

---

## 3. Product-manifold representation

```
M = R^{d_E} × D^{d_H}_{c}
```

Euclidean factor: Boolean structure (conjunction, disjointness, roles) as region operations.
Hyperbolic factor: taxonomic subsumption at low distortion.

### 3.1 Box membership — Eq. (2)

```
E_box(x, C) = Σ_i softplus_τ( |x_i − cen_i(C)| − off_i(C) )
```

### 3.2 Subsumption — Eq. (3)

```
ℓ_⊑(C, D) = Σ_i [ ReLU(L_{D,i} − L_{C,i}) + ReLU(U_{C,i} − U_{D,i}) ]
```

### 3.3 Disjointness — Eq. (4)  ⚠️ **corrected from v1**

```
ℓ_⊥(C, D) = softplus( Σ_i log softplus_τ( min(U_{C,i},U_{D,i}) − max(L_{C,i},L_{D,i}) ) − log V_min )
```

The v1 form multiplied per-dimension softplus overlaps. Because softplus is strictly
positive, that product never reaches zero even for genuinely disjoint boxes, and a product of
`d_E ≈ 64` sub-unit terms underflows in reduced precision — driving the gradient to zero
exactly where separation should be enforced. The disjointness constraint was therefore
inactive after the first epoch. Summing logarithms is numerically stable in high dimension.

**Required test (R6):** assert non-zero gradient on a synthetic overlapping pair, at bf16 and
the deployed `d_E`.

### 3.4 Roles — Eq. (5)

```
ℓ_role(C, r, D) = ℓ_⊑( B(C) ⊕ b_r , B(D) )
B(C) ⊕ b_r := ( cen(C) + b_r , off(C) )
```

`⊕` translates the centre by a learned role bump and preserves extent (dual-box EL++, Box²EL).
Domain and range restrictions are the two directional specializations.

### 3.5 Mixed-curvature cones — Eq. (6)–(7)

```
d_c(u,v)   = (2/√c) · artanh( √c · ||(−u) ⊕_c v|| )
exp^c_0(w) = tanh(√c ||w||) · w / (√c ||w||)
ψ(C)       = arcsin( K (1 − ||u_C||²) / ||u_C|| )
ℓ_cone(C,D) = max( 0, Ξ(u_D, u_C) − ψ(D) )
```

**Per-subtree curvature (new in v2).** The taxonomy is partitioned into `S` subtrees at a
fixed depth; each carries a learnable `c_s = softplus(γ_s)` optimized jointly with the
embeddings. Rationale: δ-hyperbolicity varies sharply across WordNet — densely branching
artifact hierarchies admit far more negative optimal curvature than shallow colour or
material regions, so a single global curvature is suboptimal for a heterogeneous taxonomy.
Cross-subtree distances are computed after mapping both endpoints to a shared reference
curvature via `log`/`exp` maps.

Use **RiemannianAdam** (`geoopt`) for hyperbolic parameters. Plain Adam on Poincaré
coordinates is incorrect and will drift points toward the boundary.

---

## 4. Ontological Manifold Projection (OMP)

```
r_t   = softmax_{top-k}( W_r h_t / τ_r )                              (8)
ξ_t   = ( W_E h_t , exp^c_0(W_H h_t) )                                (9)
E_O   = Σ_C r_t[C] E_box(x_t,C) + Σ_{α ∈ A_t} w_α ℓ_α(ξ_t)            (10)
ξ̃_t   = R_{ξ_t}( −η ∇^R_ξ E_O(ξ_t) )                                  (11)
h^out = h_t + s_t · g_t ⊙ W_b [ x̃_t ; log^c_0(z̃_t) ],  g_t = σ(W_g h_t) (12)
```

**Selective Ontological Correction (SOC, v3.1).** `s_t` in Eq. (12) is a per-token
*decisiveness* modulation of the write-back:

```
d_t = w_t[0] − w_t[1]           (routing margin)   or   1 − H(w_t)/log k   (entropy)
s_t = clamp( exp( κ · (d_t − mean_t d_t) ), 0.2, 5.0 ),   κ = softplus(κ_raw)   (12′)
```

`d_t ∈ [0,1]` measures how decisively the router grounds token `t`; it is mean-centred
over the sequence (the reference `mean_t d_t` is detached) so `κ` only *redistributes*
the correction budget — amplifying it on high-`d` object/attribute tokens (where object
hallucination originates) and suppressing it on low-`d` diffuse reasoning tokens. This
decouples "constrain naming" from "suppress reasoning": the tension that forced the
modules-only (hallucination-best) and task-LoRA (reasoning-best) configs apart.

**VGC — Visually-Grounded Correction (v3.2, `caoc_mode=vgdis`).** The v3.1 decisiveness
`d_t` is computed from the (task-LoRA-shifted) *text* states, which — measured on the E14
gate — makes it too uniform to separate hallucinated from grounded tokens (all SOC
variants tracked GROUND-TL). VGC replaces it with a **text↔vision disagreement**
discriminator that is independent of the text stream:

```
Φ_img = mean_{j∈image} Σ_c p_j[c] φ(c),   b_img = mean_{j∈image} Σ_c p_j[c] b(c)   (12a)
Φ_t   = Σ_c r_t[c] φ(c),                    b_t   = Σ_c r_t[c] b(c)                 (12b)
support_t = tanh( ⟨Φ_t, Φ_img⟩ + b_t + b_img + b0 ) ,   d_t = (1 − support_t)/2     (12c)
```

`φ,b,b0` are the fitted rank-`r` κ-signatures (§5); `p_j` the vis_router posterior over
image patch `j`. `support_t` is exactly the ontological compatibility (Eq. 15 κ) between
the concept mixture a token *names* and the concept mixture the *image supports*, so
`d_t` is high precisely where language asserts a concept the image does not license —
the definition of object hallucination. One inner product per token; `Φ_img` is cached at
prefill and reused across decode steps. Fed into Eq. (12′) in place of the routing margin.

The earlier v3.0 form (`s_t = w_t[0]^γ`, down-scaling only) is retained as `caoc_mode=conf`
but was found to be a **near no-op** — the renormalized top-1 weight saturates near 1, so
the `γ` gradient vanishes and `γ` never leaves its initialization (measured 0.996 vs init
1.0 after a full seed-0 run); GROUND+CAOC collapsed exactly onto GROUND-TL. The v3.1 margin
form gives a ~5× larger sharpness gradient under the same saturated routing and, crucially,
can push the correction *above* the uniform-gate level, which down-scaling cannot. See
DEFICIT_ANALYSIS D6.

`A_t` contains only axioms incident to the routed concepts — size `O(k·ā)`, independent of
total concept count. `∇^R` is the Riemannian gradient (Euclidean gradient rescaled by the
inverse metric on the hyperbolic factor).

**Terminology.** Eq. (11) is a *proximal-descent step*, one descent iteration — not a proximal
operator, which would be the exact minimizer of the Moreau envelope. v1 conflated these. The
certificate in §7 is conditioned on the post-correction point, not on exact axiom satisfaction.

**The gate is load-bearing.** It lets the model attenuate the correction when visual evidence
is strong and routing is uncertain, preventing a mis-routed concept from overwriting correct
perceptual content. **Monitor `mean(g_t)` during training**: if it saturates near 0, the
ontology is contributing nothing and any measured gain comes from elsewhere; if near 1, OMP
may be overriding perception. Log it every run.

---

## 4′. POES — Pullback Ontological Energy Steering (v4.0; replaces the §4 write-back)

§4 projects `ξ_t = P(h_t) = (x_t, z_t)`, takes one proximal step on the active-axiom
energy `E_O` (Eq. 10–11) and writes the corrected point back through a learned
`W_b` gated by `σ(W_g h_t)` (Eq. 12). The write-back is the flaw: `W_b` can
reinterpret any manifold correction as free capacity, which is how a working router
and a random router came to yield identical downstream numbers (DEFICIT D6/D7;
Suggestion.txt §2). v4.0 removes the write-back and steers the hidden state along
the *pullback* of the ontology energy through the projection:

    g_t  = ∇_{h_t} E_O( P(h_t) | A )                                (Eq. 11′)
    h'_t = h_t − η_t ‖h_t‖ · g_t / (‖g_t‖ + ε),   η_t = η₀ · p_t · g_vis(t)   (Eq. 12′)

`p_t` is the router's abstain gate (Eq. 8′b), `g_vis` the visual-evidence gate of the
entity the token attends to (identity until the ABox module lands), `η₀` learnable
(init 0.05, scale-free because the step is ‖h_t‖-relative). `A` is the image ABox
(ADR-005 §1); until it lands the energy is conditioned on the routed concepts'
active axioms exactly as in Eq. 10. The corrected manifold point used by CRD and the
certificate is `P(h'_t)`, the projection of the steered state. Trainable: `P`
(`w_e`, `x_norm`, `w_h`) and `η₀`; nothing can absorb the correction into an
unconstrained feature space, so permuting the T-Box permutes the direction
(`tests/test_poes.py`). Flag: `--steer pullback` (checkpoint key `steer`); the
`writeback` path is retained solely for the ablation row.

## 5. Sparse Axiom-Gated Cross-modal Attention (AGCA)

```
B_tj  = λ Σ_{a,b} r_t[C_a] p_j[C_b] κ(C_a,C_b)                        (13)
α_tj  = softmax_j( s_tj + B_tj )
κ(C_a,C_b) = tanh( ρ·ov − σ·dj − ζ·ang )                              (14)
κ(C_a,C_b) ≈ tanh( ⟨ φ(C_a), φ(C_b) ⟩ ),  φ(C) ∈ R^r                  (15)
```

⚠️ **corrected from v1.** Written literally, (13) needs a dense `K ∈ R^{N×N}`. At `N` of
10⁴–10⁵ that is 10⁸–10¹⁰ entries — not implementable, and the largest scalability objection to
ontology-gated attention. Two fixes, both active:

1. **Sparsity.** `r_t` keeps `k` entries and `p_j` keeps `m`, so the double sum touches `km ≪ N²`
   pairs. Required entries of `K` are *gathered*, never materialized.
2. **Rank-`r` signatures.** `φ` is precomputed once offline from the compiled geometry, giving
   `B_tj = λ ⟨ Φᵀr_t , Φᵀp_j ⟩` at `O(r)` per query–key pair.

Total cost `O(T_t T_v r + (T_t k + T_v m) r)` — linear in `r`, independent of `N`.
Both exact-sparse and rank-`r` paths stay in the codebase; E12 reports the approximation error.

---

> **v4.0 entity-aware AGCA (ADR-005 §3).** When the image ABox exists at an AGCA layer
> (AGCA layers are placed after L_r, flag `--agca-layers`), each visual key carries its
> entity's lifted posterior over T_I in place of the unsupervised `vis_router` top-m;
> background cells carry no concept. κ uses the v3.7 declared-disjointness term, so
> attention from a text token routed to C is biased toward cells whose entity is
> `⊑*`-compatible with C and away from cells whose entity is declared disjoint.

## 6. Bucketed Consistency-Regularized Decoding (CRD)

```
V(w)   = Σ_{α ∈ Ax(C_w, C_{<t})} ( 1 − truth_α )                      (16)
π′(w)  = π(w) exp(−β_t V(w)) / Σ_{w′} π(w′) exp(−β_t V(w′))           (17)
β_t    = β₀ · min( 1, H(π_t) / H₀ )                                   (18)
```

Fuzzy semantics: `μ_C = exp(−E_box)`; conjunction and implication via product t-norm and its
residuum; disjointness as `1 − μ_C·μ_D`.

⚠️ **corrected from v1.** Two changes make (17) deployable:

- **Concept bucketing.** The map `w ↦ C_w` is static and many-to-one, so `V` is computed once
  per bucket per step and broadcast. Per-step cost `O(B·ā)` with `B ≈ 10³` active buckets —
  independent of `|V|`. Tokens outside the concept lexicon get `V = 0`. v1 evaluated every
  token in a 32k–150k vocabulary at every step with no bound.
- **Entropy-gated `β`.** A fixed `β` penalizes confident and uncertain steps alike, distorting
  already-correct high-confidence predictions and inflating ECE. (18) asserts the constraint
  when the decoder is uncertain and relaxes it when confident. This is the mechanism expected
  to produce the calibration gain; ablated in Table X.

CRD requires **no additional forward pass** — it reuses cached concept regions and the routed
prefix concepts from OMP.

---

## 6′. S-CRD — span/entity/claim-level decoding (v4.0, ADR-005 §3)

Existence claims (yes/no prompts). The question is parsed to `q = ∃e: C(e)` (physical
concepts only, hubs excluded) and scored on the ABox:

    s(q)   = ê(C) − λ · min_k conflict(C, e_k)                                 (Eq. 22)
    l'_yes = l_yes + α (s − s₀),   l'_no = l_no − α (s − s₀)   at the first token   (Eq. 23)

`conflict(C, e_k)` (v4.2.6, paper Eq. 7) = max over concepts D declared disjoint with C of
v_t(D, e_k) = max( q(D|e_k)·1[q(D|e_k) ≥ τ_dj = 0.2], 1[D(e_k) ∈ S_t] ), with S_t the completed,
entity-linked positive assertions of e_k so far; the empty maximum is 0, so conflict ∈ [0, 1].
(v≤4.2.5 summed the thresholded masses over all disjoint D — including hierarchy-lifted ancestor
labels of the same evidence — and was unbounded; reproducible with GROUND_CONFLICT_REDUCE=sum.)
`ê(C)` is the ABox evidence of §1′: max of the entity lift and the pooled cell posterior
(v4.1.6) — the T-Box lift may raise calibrated cell evidence but never lower it.

Deployed claim rule (v4.1.7, replaces the additive shift of Eq. 23, which lost DEV
accuracy at every α, and its dead-zone variant of v4.1.5):

    m      = logsumexp(l_yes) − logsumexp(l_no)            (raw LM margin, before any processor)
    P(yes) = σ(a·m + b·s(q) + c)                                                 (Eq. 23′)

`(a, b, c)` and λ are fitted on the grounding DEV presence queries (2-fold cross-fitted,
never on POPE/AMBER); the yes/no logits are set so that the argmax follows P(yes) and no
other token is touched. λ is part of the fit because the conflict term is the only channel
through which an axiom edit can *lower* evidence (the pooled posterior is axiom-blind), so
λ = 0 would make the claim path causally insensitive (§9′). The fused processor runs first
in the processor list (it must see the margin the fit saw); S-CRD skips the yes/no ids.

Object assertions (open generation). For the top-K candidate tokens that begin a physical
concept name, with e_t the entity in scope (highest posterior for the last concept
asserted in the open mention span; none if the span is empty):

    penalty(C) = γ_v (τ − ê(C, e_t))⁺  +  γ_O · conflict(C, e_t)                (Eq. 24)

`conflict` is the bounded Eq. 22 maximum (v4.2.6); γ_O·conflict is the weighted term and may exceed 1,
the raw score may not. Diagnostic records (GROUND_SCRD_TRACE) carry raw_conflict, conflict_weight,
weighted_conflict_penalty, visual_penalty and total_decoding_penalty separately.

The v3.6 brake (Eq. 21) is the special case with image-level ê and γ_O = 0 and is
retired. `ground/modules/scrd.py`; α, λ, s₀, τ, γ_v, γ_O from DEV.

## 7. Soundness certificate and CCR

> **v3.7:** the certificate is *local exact* — see Changelog 3.7.0 and `ground/modules/certificate.py`; CCR_assertion is reported beside CCR_generation.

**Proposition 1 (one-sided soundness).** Let `T` be an EL T-Box whose subsumption and
disjointness axioms are exactly satisfied by the compiled boxes (`ℓ_⊑ = 0` for every `C ⊑ D`;
`B(C) ∩ B(D) = ∅` for every declared disjoint pair). If a projected point `x̃_t` satisfies
`L_C + m·1 ≤ x̃_t ≤ U_C − m·1` for some concept `C` and margin `m > 0`, then the assertion
`a : C` is consistent with `T`; `a : D` is entailed for every `D` with `C ⊑ D` in the
transitive closure; and `a : D′` is refuted for every `D′` disjoint from `C`.

Sufficient, not necessary — an assertion may be consistent without meeting the margin.
Hence `CCR ≤ OCR`, and the gap measures how much apparent consistency is *verified* rather
than merely observed.

```
CCR = #{generations whose every concept assertion satisfies the margin} / #{all generations}
```

**Geometric fidelity** — the fraction of compiled axioms exactly satisfied by the trained
geometry — is the precondition. **The certificate is vacuous without it.** Report it in every
table caption that reports CCR. Stage 2 does not begin until fidelity ≥ 0.95 (hard gate).

---

## 7A. Visual-evidence assertion brake (v3.6)

The router (§4, Eq. 8′) is a *text-context* model: it recognises which concept is
about to be named from the hidden state, and it is confident about a hallucinated
object exactly as often as about a real one, because both are produced by the same
language prior. Separating them needs an image signal. The κ-signature visual
posterior (§5) scored AUC 0.58 on POPE presence and is not that signal. The lexical
anchor `W_anchor` (Eq. 8′a) is: applied as a logit lens to the **visual** tokens it
reads which concept names the image itself "predicts".

**Evidence (Eq. 20).** At prefill, for decoder layers `L ∈ E` (deployed `E = {24, 27}`)
and every image position `v`,

    s_v[c] = ⟨ norm(h_v^L), W_anchor[c] ⟩,
    z_v[c] = ( s_v[c] − mean_c s_v ) / std_c s_v,
    e[c]   = mean_L  mean_{top-8 v} z_v[c].

`e ∈ ℝ^N` is computed once per image (one `[T_v, N]` product per layer, after the OMP
correction of that layer) and cached for the whole generation; no extra forward
pass. Measured on POPE (LAR2 s0, n = 200): AUC 0.79–0.80 on random / popular /
adversarial (`scripts/diag/diag_lens_evidence.py`).

**Brake (Eq. 21).** At each decode step, for the top-K (K = 20) candidate tokens `t`
that begin the name of a *physical* concept (a descendant of *physical entity*,
*object*, *whole*, *artifact*, *organism* or *matter*; stoplisted hubs and names
shorter than 3 characters excluded),

    ê(t)      = max { e[c] : first_tok(c) = t }                      (21a)
    logit[t] −= γ · clamp( τ − ê(t), 0, 2 ).                          (21b)

An object name the image does not evidence is suppressed in proportion to its
evidence deficit; evidenced names and non-object tokens are untouched, so
single-letter and yes/no answers are unaffected. `τ` (z-units) and `γ` (logits) are
fixed on the captions dev protocol (Table X; seeds 100–102, disjoint from the test
seeds) and recorded in `docs/DECISIONS.md`. Cost: one gather of ≤ K entries per step.

**Certificate (§7, to follow).** An assertion will be certified only if it is both
geometrically consistent (Eq. 19) and visually evidenced (`e[c] ≥ τ`); this second
condition is specified here and wired in a later patch so that CCR runs remain
comparable until then.

## 8. Training

**Stage 1 — geometry only:**
```
L_geo = α₁ L_⊑ + α₂ L_⊥ + α₃ L_role + δ L_cone + ν L_neg
```
`L_neg` (negative sampling over non-axiom pairs) prevents the degenerate solution in which all
boxes expand to cover the space. **Without it the geometry collapses** and every downstream
constraint becomes trivially satisfiable.

**Stage 2 — MLLM adaptation:**
```
L = L_task + β_g L_ground + γ L_cons + ε ( L_⊑ + L_⊥ + L_role + L_cone )
```
Geometry frozen for the first `E_f` epochs. Joint training from step 0 lets the manifold drift
to accommodate an unstable router — an instability observed in development.

Defaults live in `CLAUDE.md §3` and `configs/default.yaml`; those three must agree.

---

## 9. Metrics

| Metric | Definition | Note |
|---|---|---|
| `OCR-in` | consistency vs. training T-Box | **circular — never report alone** |
| `OCR-held` | consistency vs. 20% axiom holdout | **primary consistency metric** |
| `CCR` | Eq. (19), certified fraction | report the margin `m` used |
| Geometric fidelity | axioms exactly satisfied by geometry | precondition for CCR |
| `OVC` | mean violations per generation | |
| POPE | F1 on rand/pop/**adv** | adv is primary; rand/pop near saturation |
| CHAIR_s / CHAIR_i | caption hallucination | POPE's yes/no format cannot detect this |
| AMBER | attribute + relation hallucination | |
| MMHal | judge score | record judge model and version |
| ECE / MCE / Brier | calibration | |
| Concept-F1 | vs. Visual Genome annotations | |

**Violation-extraction integrity.** If baseline `OCR` lands near 99, the extractor is
under-detecting — most likely by only checking concepts it can confidently parse. That both
destroys discriminative headroom and contradicts the project's motivating premise. Treat a
near-ceiling baseline `OCR` as an extractor bug, not a finding.

---

## 9′. Axiom-intervention sensitivity (AIS) (v4.0, ADR-005)

`T' = T − {C ⊑ D} + {C ⊑ D'}` with weights, compiled geometry, image, prompt and router
fixed; only the logic GROUND-X consumes is re-derived (axiom index → POES energy;
closures → ABox lifting, S-CRD conflicts, claim scores, certificate; declared-disjoint
index → κ). Over DEV images whose ABox contains an entity of C, ask "Is there a D / D' /
U?" (U unrelated). `AIS = changes on dependent claims / changes on all claims`; chance =
share of dependent claims. `scripts/diag/ais.py`. Reported in Table XVIII with the
shuffled-ontology control, which must fail it.

## 10. Statistical protocol

- 5 seeds (`0–4`) for headline tables; 3 for sweeps, stated in the caption.
- Seed-level mean ± std (run-to-run stability) reported **separately** from example-level
  paired bootstrap CIs, 10,000 resamples (evidential strength). Never present one as the other.
- Holm–Bonferroni across all 13 tested hypotheses; report raw and adjusted `p`, plus Cohen's `d`.
- `Δ` must equal the difference of reported means to 2 dp — enforced by `verify_results.py`.
- Deterministic baselines run once are reported as `± 0.0` and the comparison explicitly
  labelled unpaired in seed.

---

## 11. GROUND-ONTO — ontology-controllable grounding (vNext, 2026-10-10)

Inference-only; no training. Implementation: `scripts/vnext/oc_leafscores_fast.py` (leaf evidence), workspace `scripts/oc_analyse.py` (decision),
`scripts/vnext/build_ontocontrol.py` (closure compiler). Frozen configuration: workspace `ontocontrol/FROZEN_CONFIG.json`.

- **Compilation.** For a user T-Box `T_u` (union / remove / add over groundable leaves `V`, nested category references allowed):
  `leaves_T(Q) = { C in V : T_u |= C ⊑ Q }`, computed by memoised set closure (equivalent to EL entailment for this fragment).
- **Leaf evidence**, once per image, reused across ontologies and questions:
  `m(C|I) = logsumexp(yes logits) − logsumexp(no logits)` for "Is there a/an C in the image? Answer yes or no." (image-prefix KV cache reused per leaf;
  the question is encoded in a separate pass, so the AGCA bias does not reach question tokens — §E item 19); `ê(C|I)` = region-lens evidence of §1′.
- **Fused leaf score** `s(C|I) = a·m + b·ê + c` with the config-A claim-fusion coefficients `(a,b,c) = (0.7005, 0.8221, 1.1399)`; variants: verify-only `s = m`;
  lens-only `s = logit(clip(ê, 1e-4, 1−1e-4))`, `−9` when a leaf has no evidence.
- **Decision.** `Q holds in I  iff  max_{C in leaves_T(Q)} s(C|I) > τ`, τ fitted once on DEV images (maximum DEV accuracy); an empty leaf set answers no.
- **Guarantee.** Exact conformance to `T_u` given leaf decisions; all errors come from leaf grounding. Not a guarantee of visual truth.

## E. Code-verified errata for the deployed v4.2.7 release (2026-10-11)

Found while writing `FINAL_GROUND_VNEXT_METHODOLOGY.tex` (every equation there cites the code function it matches). Where this document and the
code disagree, the deployed CODE is what produced every reported number; the items below record what the code does.

1. Deployed gx23_s* checkpoints have no_lora=True (verified in ground_modules.pt cfg; 0 LoRA tensors): backbone fully frozen. The paper already states "No LoRA adapter"; only CLAUDE.md §3 is outdated.
2. Stage-2 loss in code = L_task + 0.5 L_route + 3.0 L_mem; L_ground off under anchored router, L_cons not implemented, geometry term never runs (geometry frozen through stage 2).
3. Attention bias (AGCA) runs at layers 25-26 before the ABox layer 27 and only during prefill; the "entity-aware AGCA" never executes; bias uses the visual router top-4.
4. Bias is row-standardised with lambda=0.5, so learned lambda_A cancels; METHODOLOGY Eq.13 unstandardised.
5. Eq.15 shows tanh(<phi,phi>); code uses a signed form with a second Gram term and per-concept biases.
6. Consistency decoding uses a crisp indicator (token concept in Ref(C_cur)), not exp(-E_box); H0 defaults to 1.0 (never set to median DEV entropy).
7. Region-lens calibration in checkpoint: alpha=1.4212, z0=4.3675, tau_e=0.71 (doc: 1.452, 4.311, 0.67); null probability is constant sigma(-10).
8. Span-level visual penalty is clipped: gamma_v*min((tau - e)+, 1); doc Eq.24 unclipped.
9. Span-level "entity in scope" = last confirmed concept, not reset at mention boundaries or between generations in 4.2.7.
10. Assertion history S_t in the conflict term (Eq.7) is filled only by certify.py; empty during deployed generation.
11. e_hat(C) in code = max(max_k q(C|e_k), pooled top-8 cell posterior); doc defines only the first.
12. Cone aperture: curvature-aware form in code; doc writes the c=1 form.
13. Training-only energy steering: role axioms use the target box without translation b_r.
14. Stage-1 LR code defaults 1e-2/5e-3 (CLAUDE.md 1e-3/5e-4); deployed geometry ran 100,000 steps (default 4,000).
15. Worktree name tokenisation includes the 4.2.8-rc1 whitespace fallback by default (affects LLaVA, almost never Qwen).
16. Certificate evidence condition (tau_ev=0.5) applied in eval/certify.py, not modules/certificate.py.
17. GROUND-ONTO leaf lists come from set closure (build_ontocontrol.py), equivalent to EL entailment for this fragment (verified: oc_scaling.py correctness check).
18. GROUND-ONTO reuses config-A (a,b,c) but b multiplies image-level e_hat with no conflict term.
19. GROUND-ONTO fast path encodes the question in a separate pass, so the attention bias does not reach question tokens (validated vs slow path: mean |dm| 0.07, 1/720 sign flips).
20. Lens-only GROUND-ONTO variant uses logit(clip(e_hat)) with -9 for missing evidence, not a=0.
21. METHODOLOGY.md header says v4.2.8-rc1; deployed release is 4.2.7.
Unused at deployment (excluded from the final method): POES steering (eta=0), learned write-back/CAOC, evidence brake, additive yes/no shift,
abnormality claims (medical only), SCRD_V2, diagnostic switches, ABox spatial relations, hyperbolic coordinate at inference.

## Changelog

### doc revision 2026-10-11 (documentation only; no behaviour change)
Adds §11 (GROUND-ONTO, inference-only vNext capability, matches the vNext scripts) and §E (21 code-verified errata for deployed 4.2.7). No code, default or checkpoint changed.

### 4.2.8-rc1 (2026-10-08) — V2 recovery: deterministic caption path, tokenizer-robust name index, gated/bounded conflict-only span penalties (candidate)
Inference-only; no checkpoint, geometry, lens or evaluator change. Selected on the development pool (never on test labels); confirmation pending.
1. **Per-generation CRD state reset** (`GROUND_CRD_RESET=1`, ground_vlm.py): the entity-scope mention state of the bucketed CRD was never
   reset between generate() calls, so caption outputs depended on image order (repeat identical 21/24, reversed order 10/24). With the reset the
   caption path is byte-deterministic (24/24 on repeat / reversed order / deterministic kernels). Defect in 4.2.7 and earlier.
2. **Tokenizer-robust concept name index**: when `tokenizer(" "+name)` yields a whitespace-only first token (SentencePiece/LLaVA: ['▁','▁name']),
   the no-space tokenisation is used. In 4.2.7 every concept shared the first token '▁' on LLaVA (index 1–2 keys), making S-CRD, assertion
   confirmation and certificate pairs inert on that backbone. `GROUND_LEGACY_FIRSTTOK=1` reproduces the released behaviour.
3. **SpanCRDv2** (`GROUND_SCRD_V2=qmin=0.5,absence=gated,prefix=min,both=1,umax=1.0,cmax=2.0,dedupe=1`, with `GROUND_SCRD=0.3,0,8`): replaces
   Eq. 13's per-candidate penalty by pen(t) = min(U_max, min_{c∈C(t)} γ_o·conflict(c,e_k)·1[q(C_cur|e_k) ≥ q_min]); no visual-absence term
   (γ_v = 0); both-sides-supported abstention; one (e_k, D) proof per mention; cumulative cap C_max per (e_k, c). Measured (DEV, 200 images × 3
   seeds, paired): recall +6.7 pp [3.6, 9.5] and F1 +4.1 [1.4, 6.9] vs the 4.2.7 penalties; CHAIR_s/CHAIR_i tie with the 4.2.7 model, with the
   same checkpoints without S-CRD and with the frozen backbone. The decoder constraint therefore no longer damages supported content, but no
   hallucination reduction beyond the backbone is demonstrated — stated as such.
4. Diagnostic hooks (default off, never used for table rows): `GROUND_GEOM_ABLATE` (hyperbolic factor ablation: zero effect on deployed outputs,
   P4), E3 swap_logic now also swaps the CRD's oracle/closure (scripts/diag/ais.py).
Open: confirmation on the untouched DEV-distribution pool and val2014; LLaVA re-evaluation with the fixed index; idle-card runtime of config B.

### 4.2.7 (2026-10-04) — Existence claim: support and conflict on the same entity (G07; paper Eq. 14)
- **Change (method).** The deployed claim score (4.1.7 "image" rule) was s = ê(C) − λ_c·min_k conflict(C, e_k):
  ê could come from the spatially unbound top-k-cell fallback and the minimum ran over all entities, so the
  subtracted conflict could belong to an entity that was not the witness (in E24 every firing was of this kind).
  Deployed rule is now paper Eq. 14 verbatim (`claim_mode="entity_strict"`): s∃(C) = max_k [q(C|e_k) −
  λ_c·conflict(C, e_k)], 0 when the ABox has no entity; evidence and conflict always refer to the same entity.
  `claim_score_detail` records witness entity, evidence source, the conflict on the witness, a same-entity flag
  and the (never used) conflicts of other entities. Selection on DEV only, pre-registered (ADR-009).
- **Consequences.** Config-A claim cells (POPE, AMBER-d, MME/HB, presence-dev, E24) re-run as `ground_gx23s`
  (E55); captions/AMBER-g/MMHal unchanged (`ground_gx23c8`). Fusion refitted on DEV (strict feature, λ_c = 1).
- **Tests.** tests/test_claim_entity.py (same-entity vs different-entity; pooled evidence; figure annotation).


### 4.2.6 (2026-10-03) — Entity-scoped conflict is a bounded maximum (G06; paper Eq. 7)
- **Change (method).** `entity_conflicts` (ground/modules/abox.py) computed Σ_D q(D|e)·1[q ≥ 0.2] over
  all concepts D disjoint with C. Because q is hierarchy-lifted (Eq. 6), the same evidence was counted
  once per inherited ancestor label (tree → plant → organism …), giving values up to 19–23 in the E24/E49
  diagnostics. The paper's Eq. (7) and the intended definition are the maximum
  conflict_t(C,e) = max_{D: Disj(C,D)} max(q(D|e)·1[q ≥ τ_dj], 1[D(e) ∈ S_t]) ∈ [0, 1]. Implemented as
  `entity_conflict_detail` (raw, maximising D, source, legacy mass); `entity_conflicts` returns the raw
  maximum by default. The assertion-history term S_t is now tracked per ABox entity
  (`ImageABox.asserted`, written by `AssertConfirm` for completed, entity-linked assertions).
- **Consumers.** S-CRD Eq. 24 (`SpanCRD`), claim scores Eq. 22 (`claim_score`, both modes), the E24
  analysis rows and the E49 trace. `GROUND_CONFLICT_REDUCE=sum` reproduces v≤4.2.5 for provenance only.
- **Effect on results.** Changes generation under config B (S-CRD) and, where every entity carries disjoint
  mass, the claim score under config A. All previously reported cells were produced with the summed
  conflict (labelled v4.2.5 / `ground_gx23`); corrected-runtime cells are labelled `ground_gx23c`.
  DEV diff: G06 report (docs/G06_resolution_report.md).
- **Re-calibration (DEV only).** With conflict ≤ 1 the DEV-selected γ_O = 1 (chosen for the summed score) no longer
  produces the S-CRD effect; γ_O was re-selected on captions DEV (seeds 0–2, criterion §IV-F / ADR-008 addendum):
  γ_O = 8 (OCR-in 48.5, OVC 0.88, CHAIR_s 31.8 vs legacy 40.8 / 1.06 / 33.3; γ_O = 16 ties). Deployed corrected config B =
  GROUND_SCRD=0.3,2,8 (`gx23c_frozen_config_B.env`); method names `ground_gx23c` (γ_O=1) and `ground_gx23c8`.
- **Tests.** tests/test_conflict.py (12 cases incl. the runtime → trace → annotation path).


### 4.2.5 (2026-09-30) — Claim parser: bare-claim rule (E26)
- **Change (method).** `ClaimParser.concepts` fires the existence claim q = ∃e.C(e) only when the
  question, after removing the template lead ("is there", "does the image contain", …), a trailing
  locative/verb ("in the image", "present", "visible", "appear", "exist") and leading determiners,
  is EXACTLY one physical concept name (singular/plural; after an NP lead, non-adjective noun
  modifiers such as "stop sign" are allowed and the head is claimed). Numerals ("only one dog"),
  negation ("no person"), attributes ("the grass green", "a red car") and relations ("a mirror near
  the lamp") are different claims and are answered by the LM alone. Before 4.2.5 the last matched
  concept was claimed regardless, so attribute/count/negation/relation questions were scored with
  object-existence evidence (AMBER-d: 6,214 of 10,077 fired questions were non-bare; GQA: 52/53;
  SLAKE: 44/89; VQA-RAD: 46/48; POPE and the DEV presence sets: 0 — the rule leaves them unchanged).
- **Discovered** 2026-09-28 while inspecting which MME questions fired, before any score under the
  new rule. **DEV evidence (selection data only):** gqa_dev n=500, seed 0, frozen config A —
  accuracy 0.748 → 0.752, 20 normalised predictions changed, 18 correctness flips
  (reports/stats/e26/gqa_dev_parser425_diff.json). Adopted as a correctness fix.
- **Consequence.** Every GROUND cell on AMBER-d, GQA, SLAKE and VQA-RAD (main rows, controls,
  ablations, Table XVII sub-rows) is re-run (scripts/e26_rerun.sh); the ≤4.2.4 cells are moved to
  `_superseded_parser_v424/` (scripts/e26_relocate.sh). Baseline cells are untouched.
- Unit tests: tests/test_scrd.py (bare-claim cases).

### 4.2.4 + evaluation additions (2026-09-30) — reviewer round (no change to the deployed method)
- **E32 certification v2 (evaluation).** `ground/eval/certify.py` additionally (i) groups the
  locally certified assertions of one generation by their CRD mention scope (entity id carried with
  every certificate pair) and checks the ACCUMULATED assertions of each entity symbolically
  (pairwise Disj* under the T-Box) — the reviewer's Dog(e) ∧ Vehicle(e) case, which two local
  certificates cannot exclude; (ii) reports factual accuracy of certified vs uncertified assertions
  against COCO gold objects; (iii) reports certificate coverage of concept mentions. Role axioms
  are not part of the certificate (§7 checks unary membership, ancestors and closed disjointness
  only) and this is now stated. Proposition 1 remains local: it certifies one projected assertion.
- **E33 entity-coherent existence score (option, DEV-selected, not deployed).** `claim_mode =
  "entity"` scores s∃(C) = max( max_k [q(C|e_k) − λ·conflict(C,e_k)], pooled(C) − λ·conflict(C,e*) )
  so that evidence and conflict come from the same entity (reviewer §3). **Outcome (DEV, 1,200
  presence questions):** fused accuracy 0.9308 at λ=0 — identical to the deployed rule — and 0.9283 at
  λ ∈ {0.5, 1}; evidence-only 0.833 vs 0.838. Not adopted; Eq. 47 with `claim_mode = "image"` stays.
- **E37 oracle ABox (diagnostic only).** `GROUND_ORACLE_ABOX=<json>` replaces the lens posteriors
  by gold COCO instance boxes (q = 0.95 inside a box); never used for a table row of the method.
- **Holdout boundary (E34/E36).** 34 of 909 held-out ⊑, 1 of 829 ⊥ and 103 of 2,526 role axioms of
  the v23c split are entailed by T_train under EL⊥ closure (transitivity / inherited roles); they
  are excluded from the activated-held-out evaluation and the count is reported. The deployed
  model loads `tbox_train_pruned.json` only (tests/test_leakage.py).

### 4.2.4 (2026-09-26) — Abnormality claims; medical evidence head (Table XVII)
- **Abnormality claims.** The claim path (§6′) is extended from existence claims q = ∃e: C(e)
  to abnormality claims q = ∃e: Abnormality(e) ⊓ ∃located_in.R ("Is the liver healthy?",
  "Does the lung look abnormal?", "Does this image look abnormal?"). Evidence is obtained by
  reasoning over the T-Box: s(R) = max ê(C) over C ⊑* abnormality with C ⊑ ∃located_in.t and
  t ⊑* R or R ⊑* t (all abnormality concepts when R is the whole image); "yes" evidence is s
  for abnormal-polarity questions and 1 − s for normal/healthy-polarity ones. Fused with the LM
  margin by a separate 3-parameter rule (GROUND_FUSION_ABN) fitted on DEV; unset → off, so every
  COCO configuration is unchanged. Abnormality claims take precedence over the existence parse.
  Existence templates also accept "Does the X appear/exist …".
- **Trained evidence head (medical transfer only).** The method's RegionHead can be trained on
  in-domain supervision and initialised at the calibrated lens; for Table XVII it is trained on
  SLAKE train masks (dense per-cell targets: covered cells positive, uncovered cells negative for
  the annotated organ) + human yes/no answers + cross-location negatives, early-stopped on half A
  of the SLAKE-validation images; fusion weights are fitted on half B + clean VQA-RAD rows. The
  test splits are never read. Reported with a disclosure: the baselines are zero-shot.
### 4.2.3 (2026-09-21) — η = 0 identity fast path (inference engineering, no semantic change)
- The deployed v2.3 configuration runs POES with η×0 (`GROUND_POES_ETA=0`, ADR-005 §2 +
  4.2.x): at every OMP layer the pullback step −η‖h‖·g/‖g‖ is identically zero, yet the
  autograd pass through P and E_O was still executed for each of the 8 hooked layers at
  every decode step. E11 attribution (WORKLOG 2026-09-21): full 120 ms/token, S-CRD off
  114, S-CRD+AGCA off 113, CRD off 116, backbone 25 — the pullback gradient is the cost.
- `OMP.forward_identity` (guarded by the wrapper: eval mode, steer = pullback, exp(log η)
  == 0) returns h unchanged and the projection P(h) with the same routed ids/weights/
  route_p; the visual gate g_vis (multiplies a zero step) is skipped. Assertion
  confirmation, CRD prefix concepts, certificate pairs and the evidence lens are
  unchanged. `tests/test_omp_fastpath.py` asserts bitwise-equal hidden states and equal
  routing/corrected points against the full forward at η = 0.
- Level 2 (`GROUND_OMP_FASTPATH=2`): at η = 0 the seven upstream OMP hooks only write
  `last_top1` / `last_x` / `last_gate`, which the final hooked layer overwrites before any
  reader runs (the assertion handoff `pending_assert` is written at the final layer only),
  so they are skipped entirely; only the final layer routes/projects. Verified the same way.
- Rollout: level 1 verified 2026-09-21 — DEV presence 600/600 and captions 200/200
  predictions identical to the full path (`reports/stats/e11/fastpath1_vs_full_*.json`)
  — and made the default (`GROUND_OMP_FASTPATH=0` restores the old path). Measured
  cost 63 ms/token, prefill 399 ms (old path 120 / 443; backbone 25 / 197). Level 2
  verified the same way (presence 600/600, captions 200/200 identical;
  `reports/stats/e11/fastpath2_vs_full_*.json`) and made the default on 2026-09-22:
  38 ms/token, prefill 339 ms. `GROUND_OMP_FASTPATH=1` / `=0` select the earlier paths.
- 2026-09-22, same section (engineering, no semantic change): `ImageABox.e_hat` reads the
  top-k-mean cell evidence from a per-image cache (one batched top-k over all concepts)
  instead of a per-call column top-k; values are identical (checked exact on 2,000
  concepts; DEV prediction diff `ground_gx23_abox_dev` vs `ground_gx23_full_dev`). On
  LLaVA-1.5 the S-CRD scan had queried it ~29k times per decode step (42 s/step).
- Loader fix found during the same audit: the AGCA signature load sat inside the
  POES-η≠1 branch, so evaluations with `GROUND_POES_ETA=1` (the POES-on ablation) ran AGCA
  on randomly initialised signatures. All deployed v2.3 cells used η×0 and are unaffected;
  the three POES-on POPE cells were relocated and re-run.
### 4.2.2 (2026-09-19) — Claim path fires on existence questions only
- §6′ defines the claim path for existence claims q = ∃e: C(e); the parser had been
  triggering on any yes/no question containing a physical noun. DEV (gqa_dev, n=500,
  gx23_s0): fusion on .748 vs off .752 — the rule slightly hurts general yes/no questions
  ("Is the man wearing a hat?"), where the queried predicate is not existence. The trigger is
  now the existence template ("Is/Are there …", "Does the image contain/show …", "Is … present/
  visible/in the image"); everything else is answered by the LM alone. No effect on POPE/
  AMBER-existence prompts, which all match the template.
### 4.2.1 (2026-09-18) — T-Box v2.3: correct hierarchy for the visual vocabulary (E01)
- Finding (`scripts/diag/tbox_visual_check.py`, external gold = COCO supercategories): the
  deployed v2.2 T-Box entailed the correct category for 31.7% of COCO objects (dog ⋢
  animal, car ⋢ vehicle, apple ⋢ food; COCO "mouse" = rodent). The ABox lift — the only
  place the hierarchy can act on a claim — had nothing correct to act on.
- v2.3 construction: (i) benchmark senses fixed by a published-style COCO→WordNet 3.0 map
  plus 30 category anchors (`data/coco_wordnet_map.json`); (ii) among a name's remaining
  senses, physical-object senses outrank substance/location/abstract ones; (iii) EVERY
  WordNet hypernym path contributes its nearest in-vocab ancestor (form ∨ function:
  edible fruit ⊑ fruit ⊓ produce; wheeled vehicle ⊑ container ⊓ vehicle) — v2.2's
  first-path tree was often the non-sortal path; unsatisfiability from sortal
  disjointness is resolved by `validate()` (19 declared pairs dropped); (iv) explicit sense
  merges food.n.01 ∪ food.n.02 and appliance.n.01 ∪ n.02; (v) benchmark names and anchors
  are protected in every holdout pass. Result: 34/39 on the five WordNet-natural
  hypernyms (animal 10/10, food 10/10, appliance 4/5, vehicle 6/8, furniture 4/6); the
  misses are WordNet's own semantics (bus/train = public transport; toilet/sink =
  plumbing fixture). EL⊥ reasoner: 0 disagreements, 0 unsatisfiable concepts.
- Everything downstream (geometry, region-router calibration, grounding files, stage-2)
  is rebuilt on v2.3; v2.2 numbers stay in the WORKLOG as the diagnosed baseline.
### 4.2.0 (2026-09-18) — Shuffled-ontology control permutes logic and geometry consistently
- Finding: with the fused claim rule deployed correctly, presence-DEV is real .945/.943 vs
  shuffled .947/.945 (backbone .923/.916). The E07 "shuffled" control permuted only the
  concept↔geometry assignment; every logic-bearing structure of GROUND-X (ABox lift,
  entity conflicts, S-CRD, claim fusion, certificate closures, AIS) still read the *real*
  T-Box, so on the claim path real and shuffled were the same program by construction.
- The control is now a consistently shuffled ontology: concept i takes the geometry row,
  the curvature subtree and the axioms of concept perm[i] (`TBox.relabel`), at training
  and at inference (the loader re-derives the relabelling from the training seed; the
  geometry permutation stays baked in the saved manifold). The graph is intact, its
  attachment to concept names is destroyed — "structure without meaning".
- Consequence for reporting: every earlier real-vs-shuffled comparison tested the
  geometry-dependent modules (POES, AGCA, CRD, certificate margins) only. The v2.2
  shuffled checkpoint is re-evaluated under the new control before any gate verdict;
  a v4.2.0-trained shuffled control follows for the 5-seed tables.
### 4.1.9 (2026-09-18) — Category roots are claimable
- The claim parser reused the caption-brake physical mask, which excludes its own roots
  (animal, vehicle, person, food, furniture, …) because a caption never asserts them. That
  sent every hypernym existence claim — and every POPE/DEV "person" query — to the LM alone,
  and made the AIS dependent claims ("animal", "vehicle") unscorable by construction.
  `physical_mask(..., claimable_roots=True)` keeps `CLAIMABLE_ROOTS`; the brake mask is
  unchanged. Fusion parameters are refitted on DEV with the widened parser.
### 4.1.8 (2026-09-18) — Claim concept parsed from the question sentence only (bug fix)
- Deployed claim path parsed the concept from the *full prompt*; the harness instruction
  suffix ("… using a single word or phrase.") supplied the last match, so every deployed
  yes/no claim (stage-A shift, dead zone, fused rule, all AIS runs) scored a wrong,
  image-only concept. The DEV fits (`claim_fusion.py`) parsed the bare question and were
  correct, which is why deployment never reproduced them (fused .925 vs fitted .944).
  `ClaimParser.concepts` now parses up to the first `?`. Consequence: the stage-A
  conclusion "the additive shift hurts at every α" was measured under this bug; the
  fused rule is kept because it subsumes the shift, not because of that comparison.
### 4.1.7 (2026-09-18) — Fused yes/no claim rule (Eq. 23′)
- Additive shift (Eq. 23) hurt DEV presence accuracy at every α (0.902 → ≤ 0.76 at α = 4);
  replaced by a logistic fusion of the raw LM margin and the ABox claim score, fitted on
  DEV with 2-fold cross-fitting (`scripts/diag/claim_fusion.py`). First fit (λ = 0):
  cross-fitted +1.6 acc / +2.3 F1 over LM-only on 532 DEV queries with parsed concepts.
- Deployment fix (same day): the fused processor must read the *raw* margin — it now runs
  first in the processor list and S-CRD skips the yes/no ids; the evidence term is the
  full Eq. 22 score `ê − λ·conflict`, λ fitted jointly (grid {0, 0.5, 1}) so the axiom
  channel stays open. `GROUND_FUSION=a,b,c`, `GROUND_CLAIM=0,λ,s0`.
### 4.1.6 (2026-09-18) — ABox evidence = max(lift, pooled)
- The entity lift (§1′) had been *replacing* the pooled cell posterior, lowering evidence
  for concepts the lens sees but the router's entity set does not carry (coverage loss).
  Evidence is now `max(lifted, pooled top-8)`; the lift can only add.
### 4.1.5 (2026-09-18) — Decisive-claim dead zone (superseded by 4.1.7)
- Eq. 23 applied only when |s − s₀| ≥ δ; inside the dead zone the LM answered alone.
  Kept in `YesNoShift(dead=…)` for the ablation; not deployed.
### 4.1.4 (2026-09-18) — POES steers text positions only
- **Finding (component smoke on the trained v2.2 model):** every GROUND-X component is
  active (POES pullback on 23,968 positions, ABox gate set 21,904×, entities on 100% of
  images, all certificate pairs with evidence), but the ABox claim AUC fell from 0.944
  (write-back model, same router) to 0.896: Eq. 12′ was applied at every position, so the
  visual tokens at layers 20–27 — the evidence the lens reads (Eq. 20′) — were steered.
- **Changed (§4′):** the pullback correction is masked to non-visual positions
  (`OMP.text_only = True`; visual mask supplied by the wrapper). Visual states are evidence,
  language states are what the ontology energy corrects. Applies at training and inference;
  seeds trained before this patch are re-trained under the same recipe.

### 4.1.3 (2026-09-18) — T-Box v2.2: primary-path tree; unsatisfiability guard
- **Finding (v2.1, independent EL reasoner):** 11,148 / 30,000 concepts unsatisfiable
  (25,599 in the unpruned full T-Box) — the v2.1 builder added a subsumption edge for EVERY
  WordNet hypernym path, so multi-inheritance nodes (sky, grass, building, person) inherit
  from two declared-disjoint sortal roots (part ⊥ whole, artifact ⊥ substance, material ⊥
  fluid, …). An unsatisfiable concept refutes every certificate and claim it touches.
- **Changed (§2):** one subsumption edge per synset, from its primary hypernym path
  (WordNet's first) — a tree, so sortal disjointness is consistent by construction;
  `validate()` additionally drops any declared A ⊥ B that some concept inherits from both
  sides (safety net; 0 on v2.2); the leaf-edge holdout runs at 5% and never touches the
  5,000 most VG-frequent concepts (the benchmarks' object vocabulary keeps its ancestry).
  v2.2 train: 28,457 ⊑ / 3,588 ⊥; held 1,484 ⊑ / 896 ⊥ / 2,319 roles; 0 unsatisfiable;
  0 certificate/reasoner disagreements (300 sampled); all 78 COCO concepts connected,
  *animal* reachable from 11, *physical entity* from 77.
- All GROUND-X rows use v2.2 (`ontology_v22/`, `geometry_v22_s{seed}`); v2.1 artifacts are
  retained as `ontology_v21/`, `geometry_v21_s*`, `gx21_*` (superseded).

### 4.1.2 (2026-09-18) — Signed signature factorisation (Eq. 15′) and implicit closed disjointness
- **Finding:** on T-Box v2.1 the closed disjointness set has 67 M pairs (578 k on v2.0):
  7% of all concept pairs carry dj = 1. The rank-r fit of Eq. 15, κ ≈ tanh(⟨φₐ,φ_b⟩ + bₐ +
  b_b + b₀), failed the R6 guard (held-out RMSE 0.175 at r = 64, 0.206 at r = 128, 0.173 at
  1,500 iterations): a Gram matrix plus a constant is PSD up to that constant and cannot
  represent the sparse *signed* block pattern of declared disjointness at any rank.
- **Changed (Eq. 15′):** κ ≈ tanh(⟨φₐ,φ_b⟩ − ⟨ψₐ,ψ_b⟩ + bₐ + b_b + b₀), a difference of two
  rank-r Gram terms (indefinite); per-pair cost 2r, tables [N, 2r]. Fit unchanged otherwise
  (atanh-space MSE, 50/25/25 random/axiom/closed-disjoint sampling).
- **Changed (4.1.1, `ground/ontology/disjoint.py`):** Disj* is never materialised; a
  `DisjointOracle` over the 3.7 k declared pairs and reflexive ancestor sets answers
  disjoint(a,b), refuted(c), satisfiable(c) and a batched tensor query (D·Adj·Dᵀ) for κ.
  AGCA, the certificate, ABox conflicts (tested against T_I members on demand; T_I is now
  the ⊑*-closure only), S-CRD, CRD and AIS use it. Agreement with the materialised closure
  and the EL reasoner is unit-tested.

### 4.1.0 (2026-09-18) — T-Box v2.1: ontology construction fixes (E01, Suggestion §3/§9)
- **Finding (`scripts/diag/tbox_sanity.py`, 78 COCO concepts):** in the deployed
  `geometry_s0/tbox_train_pruned.json` 33/78 have no parent, *animal* is an ancestor of 0/78,
  *artifact* of 0/78, *physical entity* of 2/78; even `tbox_full.json` reaches *animal* from
  3/78 (dog ⊑ chap, horse ⊑ gymnastic apparatus, bird ⊑ meat). Three construction defects:
  (i) `build.py` keyed concepts by lemma string and broke VG-frequency ties by *shallower
  depth*, handing a name to its shallowest — usually wrong — WordNet sense; (ii) skip-level
  subsumption connected a concept to whatever synset carried the ancestor's name (cross-sense
  edges); (iii) the 20% holdout and stage-1's 5% fit-pruning removed children's *last*
  parent edges, disconnecting leaves (zebra ⊑ ungulate, car ⊑ wheeled vehicle).
  This is the mechanistic explanation of real ≡ shuffled in every earlier control: the
  ontology carried no correct structure for the object concepts the benchmarks measure.
- **Changed (§2):** sense selection breaks VG-frequency ties by WordNet tagged sense
  frequency, then sense number, then depth; subsumption edges only to the in-vocabulary
  ancestor whose concept IS that synset; holdout and stage-1 pruning never remove a child's
  last parent edge. Rebuilt as `data/ontology_v21/`; stage-1 refit as `geometry_v21_s0`.
  The old files are retained; all GROUND-X rows (E19 onward) use v2.1. Table I statistics
  are regenerated from the new build; OCR-in/held references for Table V will be re-scored
  for every method from stored captions under v2.1 (harness note to follow at Table V).

### 4.0.3 (2026-09-18) — ABox evidence has full concept coverage (integration-smoke fix)
- **Finding (integration smoke, lar2_s0 + deployed router, 40 DEV images):** entities on
  100% of images, all certificate pairs with evidence, but claim AUC 0.67–0.69 against
  0.95 for the same router on raw cells, and S-CRD firing ~330×/caption. Cause: `ê(C)`
  was defined only on T_I, so any queried/candidate concept outside the entities' closure
  read as unevidenced.
- **Changed (§1′, Eq. 20′):** the ABox keeps the per-cell posteriors (fp16); for C ∉ T_I,
  `ê(C)` = top-8-mean cell posterior and `ê(C, e_k)` = mean posterior over e_k's cells.
  T_I remains the index for disjointness conflicts and entity lifting only.

### 4.0.2 (2026-09-18) — Deployed region router = calibrated zero-shot lens (E18, DEV)
- **Finding (grounding DEV, 1,500 held-out COCO-train images, 3+3 present/absent queries):**
  the untrained lexical-anchor lens (Eq. 20) at layer 27 separates present/absent concepts
  at pooled AUC(top8) 0.950–0.952; a hierarchy-aware BCE head (per-concept bias + rank-64
  delta) trained on COCO-train cells reaches 0.703 @300, 0.911 @5k, 0.940 @10k, 0.956 @20k
  images (40k/seed-1: 0.950; 40k/rank-128: 0.925). The trained head's edge (+0.004) is
  within the AUC standard error and its per-concept biases were fitted on 79 categories
  (every other concept only ever a negative), so it would bias the ABox toward COCO classes.
- **Deployed (§1′):** the zero-shot lens at L_r = 27 with a global 2-parameter calibration
  fitted on DEV (`scripts/diag/lens_calibrate.py`, 600 images / 3,199 queries):
  `p(c|v) = σ(1.452 · (z_v[c] − 4.311))`, `null(v) = 1 − max_c p(c|v)`, `τ_e = 0.67`
  (DEV presence F1 0.881 on max-cell). No per-concept parameters. A trained head replaces
  it only if it beats the lens by ≥ 0.01 pooled DEV AUC (chain rule).
- Consequence: the `RegionHead` class stays (rank-1, B = 0) so the loader path is one; the
  trained heads are kept as artifacts (`region_router_s0`, `_40k_s1`, `_40k_r128_s2`).

### 4.0.1 (2026-09-18) — GROUND-X inference-time components (ADR-005 §1, §3)
- **Added:** §1′ image ABox (`abox.py`), entity-aware AGCA note in §5, §6′ S-CRD
  (`scrd.py`; Eq. 22–24), §9′ AIS (`scripts/diag/ais.py`), POES visual gate g_vis =
  0.5 + 0.5·ê(c₁) from the ABox. All gated by `use_abox`/`region_router` (checkpoint keys or
  `GROUND_ABOX`/`GROUND_SCRD`/`GROUND_CLAIM` env for DEV evaluation on existing checkpoints).
- **Dev protocol (HARNESS_CHANGELOG 2026-09-18 (2)):** `presence_dev` and `captions --split dev`
  on held-out COCO-train; every selection is made there.

### 4.0.0 (2026-09-18) — GROUND-X: POES replaces the OMP write-back (ADR-005 §2)
- **Changed (major):** the gated learned write-back (Eq. 12) is replaced by pullback
  energy steering (Eq. 11′–12′, §4′): `h'_t = h_t − η_t‖h_t‖ ∇_h E_O/‖∇_h E_O‖`. No `W_b`,
  no `W_g`; the ontology energy's gradient through the projection IS the correction.
  Certificate/CRD point = `P(h'_t)`. Tests: direction changes under a T-Box permutation,
  step norm = η_t‖h_t‖, gradients reach `P`.
- **Roadmap (ADR-005):** image ABox from a dev-selected region-concept router (E18)
  conditions the energy; entity-aware AGCA on the local ontology; span/claim-level CRD;
  local exact certificate ∧ visual evidence; axiom-intervention sensitivity (AIS).
  Go/no-go gate on seed 0 before any 5-seed run.

### 3.7.0 (2026-09-18) — Correctness batch from the external audit (Suggestion.txt §1, §6, §7, §14)
- **AGCA κ disjointness term (Eq. 14).** v2 computed `1−exp(−ℓ⊥)` with a stray `.neg()`, an
  identically-zero term in every run to date. The literal fix is also wrong: ℓ⊥ (Eq. 4) is
  large exactly when boxes overlap, the signature of a *compatible* pair, and would invert κ.
  Now `dj(a,b) = 1[(a,b) ∈ Disj*]`, the closed declared-disjointness indicator (578k pairs on
  the deployed T-Box; `DisjointIndex`), so declared-disjoint concepts are incompatible
  regardless of geometric noise. The signature fit samples 25% declared-disjoint pairs so
  the rank-r factorisation can learn the term. Semantic test: κ(compatible overlap) >
  κ(declared-disjoint overlap) at bf16 and after the fit (`tests/test_agca_semantic.py`).
  Every AGCA-bearing result predates this fix and is superseded once retrained.
- **Legacy answer-grounding loss disabled under the anchored router.** It pulled every
  answer position into the first matched concept's box; per-mention CE + membership hinge
  (v3.3/v3.5) supervise true spans only.
- **§7 Local exact certificate** (replaces margin-only): (i) EL satisfiability of C,
  (ii) margin(x̃,C) ≥ m, (iii) x̃ ∈ B(D) ∀ C ⊑* D, (iv) x̃ ∉ B(E) ∀ E ∈ Disj*({C}∪anc(C)).
  CCR_assertion reported beside CCR_generation (≈ p^k collapses by construction).
- **Packaging.** The v1 package in `src/ground` is retired to `legacy_src/` (not importable);
  `pyproject` targets the top-level `ground/`. The v3.6 evidence brake's layer/pooling
  selection used POPE test items and is demoted to a diagnostic; selection is redone on a
  COCO-train development split before any deployment (§7A caveat).

### 3.6.0 (2026-09-18) — Visual-evidence assertion brake (§7A, Eq. 20–21)
- **Finding (5-seed LAR v3.5):** the router works (Concept-F1 12.3 vs 0.0) but no downstream
  metric moves beyond seed noise; the CHAIR/OCR-in deficit to OPERA is a decoding-time
  suppression GROUND did not have, and CRD (scene scope) made CHAIR_s worse (+3.0). A router
  confidence brake cannot work: text context is confident about hallucinated objects too.
- **Diagnostic:** the κ-signature visual posterior separates present/absent objects at AUC
  0.58; the lexical anchor as a logit lens on the visual tokens at layers 24/27 reaches
  0.79–0.80 on every POPE split with no training (`scripts/diag/diag_lens_evidence.py`).
- **Added (inference only, module `ground/modules/evidence.py`):** per-image evidence `e[c]`
  cached at prefill (Eq. 20) and an `EvidenceBrake` logits processor (Eq. 21) restricted to
  physical concepts. Enabled by `use_evidence` in the config or `GROUND_EVIDENCE=τ,γ[,K]` on
  any anchored checkpoint. Tests: `tests/test_evidence.py`. Training unchanged; all LAR2
  checkpoints are reused. Certificate condition specified, not yet wired.

### 3.5.3 (2026-09-16) — Full-name assertion confirmation
- **Finding (LAR3 s0 under 3.5.2):** Concept-F1 0.100, 11 assertions/image, real content
  (*plate, bacon, breakfast; man, shirt, board, ocean*), `a`/`image` gone — but "andes"
  asserted on 129/200 images and "in time"/"ono" on dozens: multi-token names whose *first*
  token is " and", " in", " on" were confirmed by every conjunction/preposition.
- **Changed (inference only):** `AssertConfirm` keeps a list of open candidate assertions
  and advances each by the emitted token; a concept is asserted only when its **entire**
  name token sequence has been emitted (a mismatch drops the candidate). Multi-token objects
  ("parking meter", "dining table") still assert when named in full. Correction path
  unchanged; earlier 3.5.1/3.5.2 Concept-F1/CCR runs superseded and re-run.

### 3.5.2 (2026-09-16) — Stoplisted lexicon entries are never assertions
- **Finding (LAR2 s0 under 3.5.1):** assertion confirmation removed every anchor-geometry hub
  (*libertine, cuckold, andes, midway*) — Concept-F1 0.048 → 0.090, routes/image 32.5 →
  12.7 — but `a` (199/200) and `image` (195/200) remained, because the model genuinely emits
  " a" and " image" and the WordNet-derived lexicon lists them as concepts.
- **Changed (inference only):** `AssertConfirm` additionally rejects concepts whose name is in
  `MENTION_STOPLIST` (now shared from `ground/modules/router.py` with the 3.5.0 training
  target filter): an article or the prompt word is not an ontological assertion. Attributes
  (colours etc.) are not stoplisted. Correction path unchanged.

### 3.5.1 (2026-09-16) — Assertion confirmation (inference; anchored checkpoints)
- **Finding (LAR3 s0):** the target stoplist moved the biases (`a` −0.99, `image` −0.75) but
  `a` was still routed on 200/200 and `image` on 194/200 COCO captions: at the position that
  is about to emit " a", the anchor row of " a" is the top logit by many σ, which no ±1 bias
  or z-score gate can overrule. Routing is faithful to the logit-lens anchor; the error is
  treating every routed concept as an *assertion*.
- **Changed (inference only, anchored checkpoints):** a concept routed at the deepest OMP
  layer at step `t` is asserted — pushed to the CRD prefix `C_{<t}` (Eq. 16), opened as the
  entity-scope mention (3.4.0) and paired for the certificate (Eq. 19) — only if the token
  emitted at `t` begins that concept's name (`AssertConfirm`, a logits processor running one
  step later). The OMP correction, AGCA bias and abstain gate are untouched, so Table III/IV
  cells are unaffected by construction; Concept-F1 and CCR change because the model's
  assertion set changes. Legacy checkpoints keep the v2 path.

### 3.5.0 (2026-09-16) — LAR3 training: mention stoplist + all-mention membership
- **Finding (LAR2, seed 0):** the abstain gate cut routes/image 41→32 and lifted every fast
  table cell (POPE acc 88.8 / adv 86.1, GQA 59.7, SQA 88.3, MMMU 52.8, MMHal 4.06 — all ≥
  backbone on the same draw), but CCR stayed 0.000 and the hubs *a / image / libertine*
  persisted. Cause 1: WordNet-derived lexicon entries such as "a", "image", "here", "set" are
  mention *targets* in the trie, so the router is trained to fire on articles and prompt
  words. Cause 2: the Prop-1 membership hinge (2.0.12) was applied only at answer positions,
  never at mentions inside generated text, so routed objects rarely sit inside their boxes
  with the certification margin.
- **Changed (training only, opt-in):** `--mention-stoplist` removes function/prompt-word
  concepts (`MENTION_STOPLIST`, plus names < 3 chars) from router targets; `--mention-member`
  applies the membership hinge `relu(0.10 − slack)` at every routed mention position
  (target box = the mention's concept), weight `LOSS_W["member"]`. Both off by default so
  `lar2_*` seeds remain reproducible; `lar3_*` = LAR2 + both.

### 3.4.1 (2026-09-16) — Certificate covers assertions only
- With the LAR abstain gate, a decode position with `p_t ≤ 0.5` asserts no concept. The
  E05 certificate (§7, Eq. 19) therefore collects `(x̃_t, C_t)` pairs only at routed
  positions; previously every token contributed a pair, so an article routed to "a" made
  every generation uncertifiable (CCR ≡ 0 regardless of the geometry). The metric (CCR =
  certified generations / generations) and its code are unchanged; only what the model
  asserts changed. Legacy (non-anchored) checkpoints have no gate and behave as before.

### 3.4.0 (2026-09-16) — Entity-scoped CRD (Eq. 16–17 scope)
- **Finding:** with a real router prefix (LAR), scene-scope CRD — penalising every token
  of any concept disjoint with any prefix concept's ancestors — raises ontology consistency
  (OCR-in 34.0→40.5, OVC-in 1.69→1.26) but costs **+3.0 CHAIR_s / +1.2 CHAIR_i** (paired
  n=200, `lar_s0`): it forbids scene co-occurrence, which DL disjointness does not
  constrain. `Dog ⊓ Table ⊑ ⊥` is about one individual.
- **Changed:** `crd_scope=entity` — the violation energy is computed only while the current
  mention continues, against the current mention's concept `C_cur` (Eq. 17 with
  `C_{<t} := {C_cur}`); a boundary token (punctuation, determiner, conjunction,
  preposition, copula) resets the mention. The wrapper reports `(concept, routed)` for the
  last decoded position from the deepest OMP layer via `BucketedCRD.note_routed`.
- Legacy rows keep `scene` (reproducible); anchor-router checkpoints default to `entity`;
  `GROUND_CRD_SCOPE` env overrides for diagnostics only.

### 3.3.1 (2026-09-16) — LAR training: per-group learning rates
- Seed-0 gate of 3.3.0 (E15 `ground_lar`): Concept-F1 0.0004 → **0.042**, gold-concept
  recall 0.005 → 0.288, 136/200 images with a correct route (vs 2); POPE-adv +1.5, GQA +1.3
  over the backbone on the same seed-0 draw. But the abstain gate never fired at inference
  (41 routes/image; content-free hubs on 200/200 images): `b_∅` and the per-concept bias are
  scalars that moved ~1e-3 at the module LR 2e-5.
- **Changed (training only, no method change):** optimizer param groups — `b_∅`/bias at
  `--router-scalar-lr` (1e-2, no weight decay), `A,B` at `--router-delta-lr` (2e-4), the
  rest at `--lr`. Re-run as `lar2_*`.

### 3.3.0 (2026-09-16) — LAR: Lexically-Anchored Abstaining Router (Eq. 8′)
- **Root cause found (Round A on the mechanism, WORKLOG 2026-09-16).** The deployed router
  (free `W_r`, 30k classes, no per-position supervision) was measured to be random:
  Concept-F1 0.0004 on COCO; dominant routed concepts on photos were *politeness*,
  *urinary tract*, *carbamate*. Every downstream module (OMP energy, AGCA bias, CRD
  buckets, certificate) and all three v3.0–3.2 gates consumed noise — which is why
  GROUND never beat its shuffled-ontology control and CCR was 0. DEFICIT_ANALYSIS D7.
- **Replaced** the free projection with `W_r = W_anchor + A B + b` (8′a): `W_anchor[c]`
  = mean backbone LM-head row over concept `c`'s name tokens (logit-lens anchor,
  recomputed at load, never stored), rank-64 trainable delta, per-concept bias.
  Retrain-free diag: gold-object concept overlap 9→33/62, routes become "plate,
  saucer, bacon" on a breakfast image.
- **Added** a learned abstain gate `p_t = σ((s_t − b_∅)/τ_a)` on the standardized top-1
  logit (8′b). `p_t` multiplies the OMP write-back (Eq. 12), the AGCA text weights
  `r_t` (Eq. 13) and gates the CRD prefix push (Eq. 16): tokens that name no concept are
  left untouched. Diags showed lexical/statistical abstain heuristics and hard
  ontology restriction do not work — the threshold must be learned.
- **Training:** per-position router CE over `N+1` classes (null = `N`) at every lexicon
  mention in prompt *and* answer (token-trie longest match, continuation positions
  included) plus a sampled 25% of non-mention positions as null targets — replaces the
  answer-only single-concept CE of 2.0.9. Flags `--anchor-router --router-rank
  --route-null-frac` (requires `--align`). `vis_router` shares the anchor.
- Tests: `tests/test_router_anchor.py` (anchor routes a name-state to its concept; gate
  bounded; all LAR params receive gradient; target builder). Plain mode unchanged.

### 3.2.0 (2026-09-15) — VGC: Visually-Grounded Correction (Eq. 12a–c)
- **Added** `caoc_mode=vgdis`: the correction-scaling discriminator becomes the text↔vision
  ontological disagreement `d_t=(1−tanh(⟨Φ_t,Φ_img⟩+b_t+b_img+b0))/2` computed from the
  fitted κ-signatures — independent of the task-LoRA-shifted text states. Image concept
  signature `Φ_img` cached at prefill, reused per decode step; `vis_mask` drives which
  positions form it.
- **Why:** the E14 gate showed both v3.0 (conf) and all v3.1 (margin/entropy) variants
  collapse onto GROUND-TL — router-self-confidence discriminators are derived from the same
  corrupted states they mean to police, so they cannot separate hallucinated from grounded
  tokens (POPE-adv 0.817–0.825 < modules-only 0.830; DEFICIT_ANALYSIS D6). VGC's signal is
  the actual hallucination signature (name a concept the image doesn't support).
- Behavioural check: per-token scale std 0.56 at init, `soc_kappa` receives gradient, and
  the no-image path degrades to identity. Reuses `soc_kappa`; `conf` default unchanged.

### 3.1.0 (2026-09-15) — SOC: Selective Ontological Correction (Eq. 12′)
- **Replaced** the v3.0 confidence down-scaling (`s_t = w[0]^γ`) with a non-saturating,
  mean-centred decisiveness modulation `s_t = clamp(exp(κ(d_t − d̄)), 0.2, 5.0)`, where
  `d_t` is the routing margin (`w[0]−w[1]`) or `1 − H/log k`. Selectable via `caoc_mode ∈
  {conf, margin, entropy}`; `soc_kappa` sets the initial sharpness.
- **Why:** v3.0 was empirically a near no-op — the seed-0 gate showed `γ` frozen at its
  init (0.996 vs 1.0) and GROUND+CAOC identical to GROUND-TL (AMBER 85.5 vs 84.7, POPE-adv
  82.0, GQA 62.9, SQA 93.6). The renormalized top-1 weight saturates ~1, killing the `γ`
  gradient, and the down-only form cannot correct grounded tokens harder than the uniform
  gate — so it cannot cross the merged-backbone hallucination ceiling. v3.1 fixes both:
  ~5× larger sharpness gradient under saturated routing and per-token amplification up to 5×.
- Legacy `conf` mode retained for provenance; default unchanged (`conf`) so pre-v3.1
  checkpoints load identically.

### 3.0.0 (2026-09-15) — CAOC (superseded by 3.1.0; retained as `caoc_mode=conf`)

### 2.0.0 — initial v2 spec (supersedes the v1 manuscript)
- **Fixed** disjointness loss: product form → log-volume form (§3.3). The v1 form silently
  disabled the constraint.
- **Fixed** AGCA: dense `N×N` → sparse gather + rank-`r` signatures (§5). The v1 form was
  not implementable at the stated vocabulary size.
- **Fixed** CRD: full-vocabulary energy → concept bucketing (§6). v1 had no complexity bound.
- **Added** per-subtree learnable curvature (§3.5).
- **Added** entropy-gated `β_t` (§6).
- **Added** Proposition 1, CCR, geometric fidelity gate (§7).
- **Added** `OCR-held` and the stratified axiom holdout (§2, §9).
- **Defined** the `⊕` role-bump operator, undefined in v1 (§3.4).
- **Corrected** terminology: "proximal correction" → "proximal-descent step" (§4).
- **Raised** defaults: `d_E = d_H` 64 → 128; LoRA rank 16 → 64.
- **Changed** precision: fp16 → bf16 (root cause of the underflow).

<!-- Append new versions above this line. Never rewrite history. -->

### 2.0.1 — rank-r signature biases (patch)
- **Changed** Eq. (15) factorization: κ(a,b) ≈ tanh(⟨φ(a),φ(b)⟩ + b(a) + b(b) + b0).
  A pure symmetric inner product has E[⟨φa,φb⟩] = ‖mean φ‖² ≥ 0 and cannot
  represent κ's negative global mean; per-concept additive biases fix this at
  unchanged O(r) cost. Discovered by tests/test_modules.py rank-r fit test.
- **Clarified** the exact κ target symmetrizes the cone-angle term
  (average of both directions), since the factorization is symmetric.

### 2.0.2 — stage-1 trainability fixes (patch)
- **Added** separation hinge to Eq. (4) training surrogate:
  `+ softplus_τ(min_i overlap_i)`. The log-volume term bounds intersection
  VOLUME but cannot produce an EMPTY intersection (in high d every random box
  pair overlaps on every axis at negligible volume), and exact emptiness is
  Proposition 1's precondition. Discovered when stage-1 disj fidelity was 0.000
  at disj loss ≈ 0.
- **Added** two-phase stage-1 schedule (boxes 60% → +cone/role 40%),
  depth-aware offset init (parents larger), lr_E 1e-3 → 1e-2.
- **Added** convergence-time noise pruning, cap 5%/family, counts reported in
  Table I; pruned T-Box re-saved and used everywhere downstream.
- **Added** ConceptNet edge-weight filter ≥ 2.0 (multiply-attested only) in
  ontology induction — single-assertion role edges were unsatisfiable noise
  (role fidelity 0.75 → 0.96 after filtering).

### 2.0.3 (2026-09-04)
- **Changed** signature fit (Eq. 15 implementation; the inference-time form
  is unchanged): regression now runs in atanh (pre-tanh) space — fitting
  tanh(raw) to κ by MSE is unstable when κ is nearly constant (the biases
  co-adapt and run into tanh saturation; observed rmse 0.37→0.65 divergence
  on the trained s0 manifold). Batches are 50% random / 50% axiom-adjacent
  pairs so capacity concentrates where κ carries signal. Held-out κ-space
  RMSE reported per run; stage-2 refuses to train above 0.15.
- **Fixed** dtype contract at the backbone boundary: decoder streams are
  bf16, all GROUND-module math (router, OMP, AGCA) is fp32 internally, and
  only the residual write-back is cast to the stream dtype. Previously the
  mismatch raised inside the (then-silent) hook wrapper on every call,
  disabling OMP entirely — the exact silent-degradation class R6 targets.
  Hooks now count successes/failures, surface the first traceback, and
  stage-2 hard-fails if a wired module never fires (tests:
  test_forward_accepts_bf16_stream).

### 2.0.4 (2026-09-04)
- **Added** stage-2 training-time image resolution cap for the Qwen backbone:
  min 256·28², max 1024·28² pixels (≈ ≤256 visual tokens), plus an allocator-reserve trim (empty_cache) every 10 optimizer steps — variable-length sequences under create_graph fragment the 48 GB card to its ceiling (observed 40-100% OOM-skip once reserve peaked). Native-resolution
  images OOM under OMP's create_graph autograd on 48 GB (observed: an OOM
  cascade skipping up to 100% of steps). Evaluation keeps native resolution —
  the E02-validated setting. Stage-2 now aborts after 500 skipped-OOM steps
  instead of silently training on almost no data (R6).

### 2.0.5 (2026-09-04)
- **Fixed** L_ground scale: Eq. box-energy sums d_E=128 dimensions, so the
  raw term sat at O(500) against L_task ≈ O(1) and β_g=0.3 let grounding
  dominate concept-bearing samples ~100×. L_ground now uses the per-dimension
  mean (÷ d_E); β_g=0.3 unchanged and now meaningful.
- **Added** stage-2 skip of samples with encoded length T > 900 (~2-3% of the
  mixture, uniform across seeds): rare long samples spiked peak allocation
  ~+4 GB each and drove allocator fragmentation to the 48 GB ceiling over
  ~400 steps (the seed-0 OOM cascade after per-image caps were in place).

### 2.0.6 (2026-09-04)
- **Fixed** stage-2 never called `model.train()`: the HF backbone stays in
  eval mode after from_pretrained, so gradient checkpointing (gated on
  self.training) never engaged — full-activation transients (~24 GB/sample)
  OOM'd deterministically on longer samples — and the configured LoRA
  dropout 0.05 was silently inactive. GROUND modules were already
  training=True (fresh nn.Modules), masking the symptom in telemetry. This
  was the root cause behind the OOM cascades of 2.0.4/2.0.5; those
  mitigations (resolution cap, T-cap, allocator trims, context clearing)
  remain as defense in depth.

### 2.0.7 (2026-09-04)
- **Fixed** CRD was a verified no-op at decode: the prefix-concept feed
  (Eq. 16's C_{<t}, routed by OMP) was never pushed into the logits
  processor, so it always saw an empty prefix and returned scores unchanged
  (module-isolation diagnostic: no-crd ≡ full to 4 decimals; GROUND's OCR_in
  27.0 vs baseline 32.6). The OMP hook now feeds the top-1 routed concept
  per decode step (deduped, capped at 64). Every GROUND evaluation produced
  before this fix is superseded and re-run; regression test
  test_push_prefix_concept_updates_crd.

### 2.0.8 (2026-09-05)
- **Deployed configuration selected from the E07 grid**: GROUND = frozen
  backbone + trained GROUND modules (OMP/AGCA/CRD over the compiled
  geometry), WITHOUT LoRA. The LoRA variant is retained as an ablation row.
  Basis (5 seeds, paired vs Qwen2.5-VL-7B): modules-only wins POPE adv-F1
  +1.3, POPE acc +1.1 (bootstrap Δ+1.14, CI [+0.80,+1.50], p<1e-4), GQA
  +1.2 (Δ+1.16, CI [+0.44,+1.88], p=0.001), ScienceQA +0.5, MMMU +0.3,
  OCR_in +6.7, OVC −20%, CHAIR_s/CHAIR_i best-of-three; trails ≤1.0 on
  A-OKVQA/OK-VQA (within seed noise). LoRA fine-tuning on the 12k mixture
  degraded general capability by 1.5–11 points and is reported as such.
  All GROUND novelty (T-Box compilation, product-manifold geometry, the
  three in-network modules) is retained; only the backbone-adaptation
  component changes.

### 2.0.9 (2026-09-06)
- **Added** Round-2 semantic-alignment training (--align): (a) router
  supervision — cross-entropy toward the lexicon-matched gold concept at all
  answer positions (ρ=0.5); (b) the grounding pull now applies to EVERY
  answer position's corrected point, not only the final one. Motivation
  (E07 controls + E05, 5 seeds): shuffled- and random-ontology controls
  matched real GROUND on every metric, and CCR = 0.0 with step-pass 0.0 —
  the router was never told what any concept means and the projection→box
  channel never formed; all Round-1 gains were architectural. Round-2 aims
  to make the semantic channel load-bearing; its validity test is the
  RETRAINED shuffled control under the same recipe.

### 2.0.10 (2026-09-07)
- **Fixed** the projection→geometry scale mismatch: w_e's unbounded output
  sat ~30× outside the compiled box field (probe on r2_s0: mean min-slack
  −15.5 vs mean half-width 0.45; box energy ≈ 515), making Proposition-1
  certification structurally impossible (CCR 0.00 everywhere) and leaving
  the geometry unconsulted (the control-equivalence finding). The Euclidean
  projection is now x = tanh(W_e h) · s with s a trainable scale initialized
  from the manifold's own statistics (max|cen| + mean off). Round-3 pilot
  (seed 0) validates before rollout.

### 2.0.11 (2026-09-07)
- **Changed** projection matching (supersedes the 2.0.10 tanh bound, which
  saturated to the hypercube corners — probe slack −3.07 ≈ −scale exactly):
  x = LayerNorm(W_e h) with weight/bias initialized to the box-centre
  field's std/mean, so the projection starts inside the box population and
  stays in a trainable regime. Slack trajectory: −15.5 (unbounded) → −3.07
  (tanh) → target > +m.

### 3.0.0 (2026-09-15) — CAOC: Confidence-Adaptive Ontological Correction
- **New architecture contribution.** The v2 OMP write-back applied the
  ontological correction at uniform strength to every decoded position
  (Eq. 12: h←h+g·W_b·feats). Diagnosis (DEFICIT_ANALYSIS D1): uniform
  correction couples "reduce hallucination" with "suppress reasoning" —
  the modules-only config is hallucination-best but QA-weak, and the
  finetuned two-stage config recovers QA only by eroding the constraint
  (AMBER −2.6, POPE-adv −1.8). CAOC breaks the coupling: the correction is
  scaled per token by the router's top-1 concept confidence,
    h ← h + conf^γ · g · W_b·feats,  γ = softplus(θ) learnable,
  so ontology-grounded tokens (object/attribute names, where hallucination
  originates) are strongly corrected while low-confidence reasoning tokens
  pass through nearly unconstrained. Applied on a task-adapted (LoRA-merged)
  backbone, the goal is a SINGLE config strong on both hallucination and
  reasoning. Novelty: input-adaptive (vs uniform) neuro-symbolic constraint;
  also gives the router a direct role in modulating correction. Toggled by
  cfg.caoc; off reproduces v2.0.14 exactly (γ inactive).

### 2.0.14 (2026-09-12)
- **Changed** AGCA bias application: the κ-compatibility bias is now
  standardized per text-query row over visual keys and scaled by λ
  (b' = λ·(b−μ)/σ), making λ "logit units of ontology preference".
  Basis: the raw bias was orders of magnitude below attention logits —
  E10's λ sweep was flat from 0 to 2 and the w/o-AGCA ablation matched
  or beat full GROUND (3 seeds), i.e. AGCA was a near-no-op. Vintage
  behavior reproducible via GROUND_AGCA_RAW=1. Deployed pending the E13
  two-stage gate evals; all GROUND rows re-run if adopted.

### 2.0.13 (2026-09-08)
- **Added** backbone generality deployment (Table VI): GROUND modules
  attach to LLaVA-1.5-7B unchanged (same OMP/AGCA/CRD, same geometry
  checkpoints; image-token id read from the backbone config). One
  behavioural addition: when the attention implementation passes no mask
  (SDPA no-padding fast path), AGCA now synthesizes the causal mask
  explicitly before adding B_tj — on Qwen this path never triggered, so
  deployed Qwen semantics are unchanged.

### 2.0.12 (2026-09-07)
- **Added** membership hinge L_mem = relu(0.10 − min-dim slack) at answer
  positions, weight μ=3.0 (--align runs): optimizes Proposition-1
  membership directly. Basis: after 2.0.11's scale matching, step-pass
  moved 0 → 0.004 — the channel exists, the smooth per-dim energy at
  β_g=0.3 is simply too gentle to drive 128-dim membership. Hinge target
  0.10 = 2× the reported margin.
