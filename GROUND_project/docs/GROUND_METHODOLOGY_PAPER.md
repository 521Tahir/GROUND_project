# GROUND: Ontology-Grounded Multimodal Generation — Methodology

*Paper-ready description of the method as implemented (code version = METHODOLOGY.md v4.2.4).
This document describes the method only; it contains no results.*

---

## 1. Overview

A multimodal large language model (MLLM) answers questions about an image and describes it in
free text. Its errors of interest are *ontologically inconsistent* statements: asserting an
object that the image does not contain ("there is a dog"), typing one entity with two
incompatible concepts ("the dog is a vehicle"), or declaring an organ healthy while a lesion
located in it is visible. GROUND attaches a formal ontology to a frozen MLLM and uses it in
four places:

1. **Offline compilation (Stage 1).** A Description-Logic terminology (T-Box) is compiled into
   a mixed-curvature product manifold in which subsumption, disjointness and role axioms
   become geometric relations between regions.
2. **In-network integration (Stage 2).** Light modules read the MLLM's hidden states, route
   them to ontology concepts, project them onto the manifold, bias cross-modal attention by
   ontological compatibility, and constrain decoding.
3. **Image-level ontology grounding (inference).** An *image ABox* — a set of typed entities
   with evidence scores — is built from the model's own visual tokens during the prefill pass,
   and closed under the T-Box.
4. **Claim-level reasoning and certification (inference).** Yes/no questions are parsed into
   DL claims (existence and abnormality claims), scored by reasoning over the ABox and T-Box,
   and fused with the language model's own belief; generated concept assertions receive a
   *local exact soundness certificate*.

The backbone (vision encoder and language model) is frozen throughout. All parameters that
are fitted on data are fitted on training or development splits; no quantity is selected on a
test split.

---

## 2. Preliminaries and notation

### 2.1 Description-Logic terminology

We use the lightweight logic EL⊥ with role restrictions. Let $\mathsf{N_C}$ be a finite set
of atomic concepts ($|\mathsf{N_C}| = N$) and $\mathsf{N_R}$ a set of roles. The T-Box
$\mathcal{T}$ contains axioms of three forms:

| Form | Reading |
|---|---|
| $C \sqsubseteq D$ | every $C$ is a $D$ (subsumption) |
| $C \sqcap D \sqsubseteq \bot$ | nothing is both $C$ and $D$ (disjointness) |
| $C \sqsubseteq \exists r.D$ | every $C$ stands in relation $r$ to some $D$ (role restriction) |

$\sqsubseteq^*$ denotes the reflexive–transitive closure of subsumption, and
$\mathrm{anc}(C) = \{D : C \sqsubseteq^* D, D \neq C\}$. Declared disjointness propagates
downward: the closed disjointness relation is

$$
\mathrm{Disj}^*(C, D) \iff \exists\, A \sqsupseteq^* C,\; B \sqsupseteq^* D :\;
(A \sqcap B \sqsubseteq \bot) \in \mathcal{T}.
$$

A concept $C$ is **unsatisfiable** iff two of its reflexive ancestors are declared disjoint.
$\mathrm{Disj}^*$ is never materialised. A disjointness oracle answers $\mathrm{Disj}^*(C,D)$,
$\mathrm{refuted}(C) = \{E : \mathrm{Disj}^*(C,E)\}$ and $\mathrm{sat}(C)$ from the declared
pairs and the ancestor sets, and supports batched tensor queries.

An **ABox** $\mathcal{A}$ contains assertions $C(e)$ about individuals $e$; in GROUND the
individuals are image regions (§6).

### 2.2 The multimodal model

The MLLM receives an image $I$ and a prompt. The vision encoder produces visual tokens that are
merged into a grid of $g_h \times g_w$ cells and placed in the decoder input alongside text
tokens. $h_t^{(\ell)} \in \mathbb{R}^{H}$ is the hidden state of position $t$ after decoder
layer $\ell$. $\mathcal{V}$ is the set of visual positions, $\mathcal{W}$ the text vocabulary,
$W_{\mathrm{LM}} \in \mathbb{R}^{|\mathcal{W}| \times H}$ the language-model head and
$\mathrm{norm}(\cdot)$ the decoder's final normalisation. $\pi_t$ denotes the next-token
distribution at decode step $t$.

---

## 3. Ontology construction

### 3.1 Concept inventory and sense selection

Concepts are WordNet noun synsets filtered for visual realisability. Candidate synsets are
ranked by Visual Genome (VG) object frequency, and the top $N$ are kept. Each concept is named
by a lemma. When several synsets share a lemma, the sense is chosen in this order:

1. a fixed map from benchmark object categories to WordNet senses, plus category anchors
   (*animal, vehicle, food, furniture, …*);
2. physical-object senses before substance, location and abstract senses;
3. higher WordNet tagged-sense frequency;
4. lower sense number;
5. greater depth.

### 3.2 Axioms

**Subsumption.** For every WordNet hypernym path of a concept, one edge $C \sqsubseteq D$ is
added to the nearest in-vocabulary ancestor $D$ on that path. Using all paths, not only the
first, preserves both *form* and *function* parents (e.g. *wheeled vehicle* ⊑ *container* and
*wheeled vehicle* ⊑ *vehicle*). Edges go only to the concept that *is* the ancestor synset,
never to another sense with the same name. Designated sense merges unify split senses of
category roots.

**Disjointness.** Sibling concepts $A, B$ under a shared parent (families of 2–60 children)
are declared disjoint when all three hold:

- they are not WordNet-related;
- neither is a person role;
- their within-object VG co-occurrence ratio is at most a threshold $\theta_{\mathrm{dj}}$:

$$
\frac{\mathrm{cooc}(A,B)}{\max(\min(\mathrm{cnt}(A), \mathrm{cnt}(B)), 1)} \le \theta_{\mathrm{dj}}
\quad (\min(\mathrm{cnt}(A),\mathrm{cnt}(B)) \ge 5).
$$

**Roles.** Five roles — *hasPart*, *usedFor*, *atLocation*, *madeOf*, *hasAttribute* —
produce axioms $C \sqsubseteq \exists r.D$ from ConceptNet and VG attribute and relation
statistics.

### 3.3 Validation

The T-Box is checked with an EL⊥ satisfiability test. A declared disjointness $A \sqcap B
\sqsubseteq \bot$ is dropped if it is inconsistent in either of two ways:

- $A \sqsubseteq^* B$, $B \sqsubseteq^* A$, or $A = B$;
- some concept inherits from both $A$ and $B$, which would make that concept unsatisfiable.

After validation no concept is unsatisfiable. An unsatisfiable concept would refute every
claim and certificate that touches it.

### 3.4 Axiom holdout

Before any training touches the ontology, 20% of the axioms are withheld from every stage. The
holdout is taken as whole units:

- whole disjointness families;
- whole role signatures, grouped by role;
- a subtree-stratified share of subsumption edges.

Two further constraints apply. A child's last remaining parent edge is never held out. Edges
on the ancestor chains of benchmark vocabulary and category anchors are protected. The
held-out axioms define the consistency metric $\mathrm{OCR}_{\mathrm{held}}$ (§11). A
per-axiom random holdout is not used, because it leaks through transitive closure.

### 3.5 Domain ontology (medical transfer)

For radiology VQA the same pipeline builds a medical T-Box from openly released sources.

- **Organs.** Organs and organ systems come from SLAKE's knowledge graph, with organ ⊑
  $\exists$*part\_of*.system axioms.
- **Diseases.** Diseases carry $\exists$*located\_in* axioms to their body locations.
- **Training-split labels.** Detection labels from SLAKE's training split add organs, lateral
  subtypes (*left lung* ⊑ *lung*) and findings such as *liver cancer* ⊑ *tumor* ⊑ *lesion* ⊑
  *abnormality*. Findings that name an organ also get *located\_in* axioms.
- **Question vocabulary.** Finding phrases are mined from training existence questions, only
  on images absent from the test split.
- **Upper level.** *anatomical structure* and *abnormality* sit under *physical entity*;
  *imaging modality* and *image plane* sit under *abstraction*.
- **Disjointness.** Sibling organs are pairwise disjoint unless they stand in a part–whole
  relation. The top-level categories are disjoint, as are the modalities and the planes.

---

## 4. Stage 1 — Compiling the T-Box into geometry

### 4.1 Product manifold

Each concept is embedded in
$$
\mathcal{M} = \mathbb{R}^{d_E} \times \mathbb{D}^{d_H}_{c},
$$
a Euclidean factor that represents Boolean structure (containment, disjointness, roles) as
region operations, and a Poincaré-ball factor of curvature $-c$ that represents the taxonomy at
low distortion.

- **Euclidean box.** $\mathcal{B}(C) = (\mathrm{cen}_C, \mathrm{off}_C)$ with
  $\mathrm{off}_C \ge 0$ and corners $L_C = \mathrm{cen}_C - \mathrm{off}_C$,
  $U_C = \mathrm{cen}_C + \mathrm{off}_C$.
- **Hyperbolic point.** $u_C \in \mathbb{D}^{d_H}_{c_{s(C)}}$ defines an entailment cone.

### 4.2 Axiom losses

Let $\mathrm{sp}_\tau(x) = \tau \log(1 + e^{x/\tau})$ be the softplus with temperature $\tau$.

**Box membership** (energy of a point $x$ with respect to concept $C$):
$$
E_{\mathrm{box}}(x, C) = \sum_{i=1}^{d_E} \mathrm{sp}_\tau\!\big(|x_i - \mathrm{cen}_{C,i}| - \mathrm{off}_{C,i}\big). \tag{1}
$$

**Subsumption** $C \sqsubseteq D$ (box of $C$ inside box of $D$):
$$
\ell_{\sqsubseteq}(C,D) = \sum_{i} \big[\mathrm{ReLU}(L_{D,i} - L_{C,i}) + \mathrm{ReLU}(U_{C,i} - U_{D,i})\big]. \tag{2}
$$

**Disjointness** $C \sqcap D \sqsubseteq \bot$ is a log-volume penalty on the intersection,
with $V_{\min}$ a volume floor:
$$
\ell_{\bot}(C,D) = \mathrm{softplus}\!\Big(\sum_{i} \log \mathrm{sp}_\tau\big(\min(U_{C,i},U_{D,i}) - \max(L_{C,i},L_{D,i})\big) - \log V_{\min}\Big). \tag{3}
$$
The sum of logarithms is numerically stable in high dimension. A product of per-dimension
overlaps never reaches zero and underflows in reduced precision, which silently disables the
constraint.

**Role restriction** $C \sqsubseteq \exists r.D$. A learned role translation $b_r$ moves the
centre and keeps the extent:
$$
\ell_{\mathrm{role}}(C,r,D) = \ell_{\sqsubseteq}\big(\mathcal{B}(C) \oplus b_r,\; \mathcal{B}(D)\big),\qquad
\mathcal{B}(C) \oplus b_r := (\mathrm{cen}_C + b_r,\; \mathrm{off}_C). \tag{4}
$$

**Hyperbolic entailment cones.** With Möbius addition $\oplus_c$,
$$
d_c(u,v) = \tfrac{2}{\sqrt c}\,\mathrm{artanh}\!\big(\sqrt c\,\|(-u)\oplus_c v\|\big),\qquad
\exp^c_0(w) = \tanh(\sqrt c\|w\|)\,\frac{w}{\sqrt c\|w\|}, \tag{5}
$$
the half-aperture of the cone at $u_D$ and the cone loss are
$$
\psi(D) = \arcsin\!\Big(K\,\frac{1-\|u_D\|^2}{\|u_D\|}\Big),\qquad
\ell_{\mathrm{cone}}(C,D) = \max\big(0,\; \Xi(u_D,u_C) - \psi(D)\big), \tag{6}
$$
where $\Xi(u_D,u_C)$ is the angle at $u_D$ between the cone axis and the geodesic to $u_C$.

**Per-subtree curvature.** The taxonomy is partitioned into $S$ subtrees. Each subtree
$s$ has a learnable curvature $c_s = \mathrm{softplus}(\gamma_s)$. Cross-subtree distances are
computed after mapping both points to a shared reference curvature through
$\log_0/\exp_0$.

**Negative sampling.** Random concept pairs $(A,B)$ that are not related by an axiom are pushed
apart. The loss $\ell_{\mathrm{neg}}$ penalises the intersection volume of their boxes. It
prevents the degenerate solution in which all boxes grow to cover the space.

### 4.3 Objective and optimisation

$$
\mathcal{L}_{\mathrm{geo}} = \alpha_1 \mathcal{L}_{\sqsubseteq} + \alpha_2 \mathcal{L}_{\bot} + \alpha_3 \mathcal{L}_{\mathrm{role}} + \delta\,\mathcal{L}_{\mathrm{cone}} + \nu\,\mathcal{L}_{\mathrm{neg}}, \tag{7}
$$

Each $\mathcal{L}_\bullet$ is the mean of the corresponding per-axiom loss over a sampled batch
of training axioms. Training proceeds in two phases:

- **Phase A (first 60% of the steps):** only box containment, disjointness and negatives are
  optimised.
- **Phase B:** cone and role terms are added.

Euclidean parameters use AdamW. Hyperbolic parameters use Riemannian Adam, because plain Adam
on Poincaré coordinates drifts toward the boundary. Both use a cosine schedule.

### 4.4 Geometric fidelity and the gate

The **geometric fidelity** of a trained geometry is the fraction of training axioms that it
satisfies *exactly*:

- containment for $\sqsubseteq$;
- empty intersection for $\bot$;
- containment of the role-translated box for role restrictions.

At the end of training, at most a fraction $\kappa_{\mathrm{prune}}$ of the worst-realised
axioms in each family may be pruned from the *training* T-Box used downstream. Two kinds of
edge are never pruned: a child's last parent edge, and an edge on a protected ancestor chain.
**Stage 2 starts only if fidelity ≥ 0.95.** Below this value the certificate of §8 is vacuous.

---

## 5. Stage 2 — In-network integration

Integration touches three places in the frozen MLLM:

- the hidden states of the last $L_{\mathrm{OMP}}$ decoder layers (routing and projection);
- the attention of selected layers (AGCA);
- the decoding distribution (CRD).

### 5.1 Lexically-anchored abstaining router (LAR)

A router maps a hidden state to a sparse distribution over concepts. Its concept matrix is
anchored to the language model's own vocabulary. $W_{\mathrm{anchor}}[C]$ is the mean
LM-head row over the tokens of $C$'s name, recomputed from the frozen backbone at load time
and never stored. The router is
$$
W_r = W_{\mathrm{anchor}} + A B + \mathbf{b},\qquad A \in \mathbb{R}^{N\times r_R},\; B \in \mathbb{R}^{r_R \times H}, \tag{8a}
$$
$$
o_t = W_r\,\mathrm{norm}(h_t),\qquad r_t = \mathrm{softmax}_{\text{top-}k}(o_t/\tau_r). \tag{8b}
$$
A learned abstention gate decides whether position $t$ names a concept at all. The gate
operates on the standardised top-1 logit:
$$
s_t = \frac{\max_C o_t[C] - \mathrm{mean}_C\, o_t}{\mathrm{std}_C\, o_t},\qquad
p_t = \sigma\!\Big(\frac{s_t - b_\varnothing}{\tau_a}\Big). \tag{8c}
$$
Positions with low $p_t$ (articles, function words, reasoning tokens) receive no ontological
treatment downstream.

### 5.2 Manifold projection and ontology energy

A position is projected onto the manifold by a learned map $P$:
$$
\xi_t = P(h_t) = \big(x_t,\; z_t\big) = \big(\mathrm{LN}(W_E h_t),\; \exp^{c_1}_0(W_H h_t)\big), \tag{9}
$$
where $c_1$ is the curvature of the top-routed concept's subtree. The **ontology energy** of
the projected point combines three terms:

- membership in the routed concepts' boxes;
- penalties from the *active axioms* $\mathcal{A}_t$ incident to the routed concepts;
- a cone term for the top concept.

$$
E_O(\xi_t) = \sum_{C} r_t[C]\,E_{\mathrm{box}}(x_t, C)
+ \sum_{C}\sum_{\alpha\in\mathcal{A}(C)} r_t[C]\,e_\alpha(x_t)
+ \tfrac{1}{10}\,\ell_{\mathrm{cone}}(z_t, u_{C_1}), \tag{10}
$$
$$
e_\alpha(x) =
\begin{cases}
E_{\mathrm{box}}(x, D) & \alpha = (C \sqsubseteq D) \\
\mathrm{ReLU}\big(\tfrac12 - E_{\mathrm{box}}(x, D)\big) & \alpha = (C \sqcap D \sqsubseteq \bot).
\end{cases}
$$
$|\mathcal{A}_t| = O(k\,\bar a)$, where $\bar a$ is the mean number of axioms per concept.
The cost is therefore independent of $N$.

### 5.3 Pullback ontological energy steering (POES)

The hidden state is moved against the gradient of the ontology energy *pulled back through
the projection*:
$$
g_t = \nabla_{h_t}\,E_O\big(P(h_t)\big), \tag{11}
$$
$$
h'_t = h_t - \eta_t\,\|h_t\|\,\frac{g_t}{\|g_t\| + \epsilon},\qquad
\eta_t = \eta_0\, p_t\, g^{\mathrm{vis}}_t\,\mathbb{1}[t \notin \mathcal{V}]. \tag{12}
$$
Three properties make the correction ontology-specific:

- **No learned write-back matrix.** The direction is the energy gradient itself, so no module
  can reinterpret the correction as free capacity. Permuting the T-Box permutes the direction.
- **Scale-free step.** The step is relative to $\|h_t\|$.
- **Gated where it applies.** The step is masked to text positions (visual states are the
  evidence the ABox reads), scaled by the abstention gate $p_t$, and scaled by the visual gate
  $g^{\mathrm{vis}}_t = \tfrac12 + \tfrac12\,\hat e(C_1)$, the ABox evidence (§6) for the
  routed concept.

The corrected manifold point used by decoding and certification is
$\tilde\xi_t = P(h'_t) = (\tilde x_t, \tilde z_t)$. The step size $\eta_0$ is learned in
Stage 2 and scaled at inference by a factor selected on development data. When that factor is
0, (12) is the identity: the routing, the projection $P(h_t)$ and the assertion bookkeeping
are unchanged, and the gradient (11) need not be computed (§10).

### 5.4 Sparse axiom-gated cross-modal attention (AGCA)

**Compatibility.** Two concepts are compatible when their boxes overlap, they are not
declared disjoint, and their cones are aligned:
$$
\kappa(C_a, C_b) = \tanh\!\big(\rho\,\mathrm{ov}(C_a,C_b) - \sigma\,\mathrm{dj}(C_a,C_b) - \zeta\,\mathrm{ang}(C_a,C_b)\big), \tag{13}
$$
where
- $\mathrm{ov}$ is the normalised box overlap;
- $\mathrm{dj}(C_a,C_b) = \mathbb{1}[\mathrm{Disj}^*(C_a,C_b)]$, so declared-disjoint pairs are
  incompatible regardless of geometric noise;
- $\mathrm{ang}$ is the cone angle.

**Signed low-rank signatures.** A dense $N\times N$ compatibility matrix cannot be stored at
$N \sim 10^4$–$10^5$. $\kappa$ is instead factorised by two rank-$r$ signature tables and
biases:
$$
\kappa(C_a,C_b) \approx \tanh\!\big(\langle\phi_a,\phi_b\rangle - \langle\psi_a,\psi_b\rangle + \beta_a + \beta_b + \beta_0\big),\quad \phi,\psi \in \mathbb{R}^{N\times r}. \tag{14}
$$
The difference of two Gram terms is indefinite, which lets the factorisation represent the
sparse *signed* block pattern of declared disjointness. A single PSD Gram term cannot. The
signatures are fitted offline by mean-squared error in $\mathrm{atanh}$-space on sampled
pairs: 50% random, 25% axiom pairs and 25% closed-disjoint pairs.

**Attention bias.** For a text query $t$ with abstention-weighted routing $\tilde r_t = p_t
r_t$ and a visual key $j$ with concept distribution $q_j$, the raw bias is
$$
b_{tj} = \sum_{a,b} \tilde r_t[C_a]\, q_j[C_b]\, \kappa(C_a,C_b)
= \big\langle \Phi^\top \tilde r_t, \Phi^\top q_j\big\rangle - \big\langle \Psi^\top \tilde r_t, \Psi^\top q_j\big\rangle + \dots \tag{15}
$$
It is computed from gathered signature rows at cost $O(r)$ per pair and is independent of $N$.
The visual key distribution $q_j$ is **entity-aware**: when the image ABox exists (§6), cell
$j$ carries the top-$m$ lifted posterior of its entity, and background cells carry none. The
bias is standardised over the visual keys of each text row and added to the attention logits
at the AGCA layers:
$$
B_{tj} = \lambda\,\frac{b_{tj} - \mathrm{mean}_{j'} b_{tj'}}{\mathrm{std}_{j'} b_{tj'}},\qquad
\alpha_{tj} = \mathrm{softmax}_j\big(s_{tj} + B_{tj}\big), \tag{16}
$$
so $\lambda$ is measured in logit units of ontological preference. The effect is that a text
token routed to $C$ attends more to image regions whose entity is ⊑-compatible with $C$ and
less to regions declared disjoint with it.

### 5.5 Bucketed, entity-scoped consistency-regularised decoding (CRD)

Fuzzy truth values come from the manifold: $\mu_C(x) = \exp(-E_{\mathrm{box}}(x,C))$, with
product t-norm conjunction, its residuum as implication, and disjointness truth $1 -
\mu_C\mu_D$.

**Violation energy.** A candidate token $w$ that begins the name of concept $C_w$ is scored by
$$
V(w) = \sum_{\alpha\in \mathrm{Ax}(C_w,\, C_{\mathrm{cur}})} \big(1 - \mathrm{truth}_\alpha\big). \tag{17}
$$
The scope is the concept $C_{\mathrm{cur}}$ of the *current mention*. A boundary token
(punctuation, determiner, conjunction, preposition, copula) resets the scope. Disjointness
constrains one individual, not the co-occurrence of objects in a scene.

**Reweighting.**
$$
\pi'_t(w) = \frac{\pi_t(w)\,\exp(-\beta_t V(w))}{\sum_{w'}\pi_t(w')\exp(-\beta_t V(w'))},\qquad
\beta_t = \beta_0 \min\!\Big(1, \frac{H(\pi_t)}{H_0}\Big). \tag{18}
$$
The entropy gate enforces the constraint when the decoder is uncertain and relaxes it when it
is confident. The map $w \mapsto C_w$ is static and many-to-one, so $V$ is computed once per
concept bucket and broadcast. The per-step cost is $O(B\bar a)$ for $B$ active buckets,
independent of $|\mathcal{W}|$. CRD needs no extra forward pass.

### 5.6 Assertion confirmation

A concept routed at the deepest integrated layer at step $t$ becomes an **assertion** only
when the tokens emitted from step $t$ onward spell its *entire* name. Stop-listed entries
(articles, prompt words, names shorter than 3 characters) are never assertions. Assertions
feed three places:

- the CRD mention scope;
- the entity scope of span-level decoding (§7.5);
- the certificate (§8).

---

## 6. The image ABox

### 6.1 Cell-level concept posteriors

At the prefill pass, the visual states at a region layer $L_r$ are read through the same
lexical anchor used by the router. This is a *logit lens* on the visual tokens:
$$
\mathbf{s}_v = W_{\mathrm{anchor}}\,\mathrm{norm}(h_v^{(L_r)}) \in \mathbb{R}^N,\qquad
z_v[C] = \frac{\mathbf{s}_v[C] - \mathrm{mean}_{C'}\mathbf{s}_v[C']}{\mathrm{std}_{C'}\mathbf{s}_v[C']}, \tag{19}
$$
with a global two-parameter calibration and a background (null) score:
$$
q(C \mid v) = \sigma\big(a\,(z_v[C] - z_0)\big),\qquad \mathrm{null}(v) = 1 - \max_C q(C \mid v). \tag{20}
$$
$(a, z_0)$ are fitted on development presence questions by logistic regression. The region
layer $L_r$ is selected on development AUC. No per-concept parameter is fitted, so the lens
applies to every concept of the ontology, including concepts never seen in training.

**Trained variant (domain transfer).** The general region head is
$$
q(C\mid v) = \sigma\big(\gamma\, z'_v[C] + \beta_C\big),\qquad
z'_v = \mathrm{zscore}\big(\mathrm{norm}(h_v) W_{\mathrm{anchor}}^\top + (\mathrm{norm}(h_v) A_v) B_v\big),
$$
with a rank-64 correction $A_v B_v$ and per-concept biases $\beta_C$. Initialised with $B_v = 0$
and $(\gamma, \beta_C)$ set from (20), it *equals* the lens at step 0. For a new domain it can
be trained on in-domain supervision:

- **image level:** binary cross-entropy of the top-8-mean logit;
- **cell level (optional):** dense targets. A cell covered at least 50% by an annotated
  organ's mask is positive, a cell with no coverage is negative for that organ, and cells in
  between are ignored.

Negatives are only labels that are known to be absent, in one of two ways. Human "no"
answers mark a concept absent from that image. Concepts that occur only at a *different* body
location are absent by construction. Masks are precise but incomplete, so an unannotated
organ is never treated as absent. The head is early-stopped on held-out development images.

### 6.2 Entities and the local ontology

The per-cell posteriors are turned into entities as follows.

1. A cell $v$ is foreground if $\max_C q(C\mid v) \ge \tau_e$ and $\max_C q(C\mid v) >
   \mathrm{null}(v)$.
2. Foreground cells are grouped by their top concept.
3. Each group is split into 4-connected components. Components of at least 2 cells are
   entities $e_k$, typed with that concept and carrying the mean posterior and a bounding box.
4. At most 24 entities are kept, ranked by posterior × area.

**Hierarchy lift.** Each entity has a posterior over its local ontology that is closed under
subsumption:
$$
q(C \mid e_k) = \mathrm{mean}_{v \in e_k}\, q(C\mid v),\qquad
q(D \mid e_k) \leftarrow \max\big(q(D\mid e_k),\, q(C\mid e_k)\big)\;\; \forall D \sqsupseteq^* C, \tag{21}
$$
applied from children to parents in one pass, so evidence for *dog* is evidence for *animal*.

**Local ontology.** The image's local ontology is
$$
\mathcal{T}_I = \bigcup_k \big(\{C(e_k)\} \cup \mathrm{anc}(C(e_k))\big),
$$
and disjointness conflicts are tested against it on demand. Spatial relations *left\_of*,
*above* and *near* are added between entity boxes.

**Image-level evidence.** The evidence for a concept is the larger of the entity lift and a
pooled cell score:
$$
\hat e(C) = \max\Big(\max_k q(C\mid e_k),\;\; \mathrm{mean}_{\text{top-8 } v}\, q(C\mid v)\Big),\qquad
\hat e(C, e_k) = q(C\mid e_k). \tag{22}
$$
The lift can raise calibrated cell evidence but never lower it. The pooled term covers
concepts outside $\mathcal{T}_I$. All downstream products are indexed by $\mathcal{T}_I$, of
size $10^2$–$10^3$, never by the full vocabulary.

**Disjointness conflict** of asserting $C$ on entity $e_k$ (v4.2.6; the maximum avoids counting the same evidence once per inherited ancestor label, and $S_t$ is the set of completed, entity-linked positive assertions of $e_k$; the empty maximum is $0$):
$$
\mathrm{conflict}_t(C, e_k) = \max_{D:\,\mathrm{Disj}^*(C,D)} \max\!\big( q(D\mid e_k)\,\mathbb{1}[q(D\mid e_k)\ge \tau_{dj}],\; \mathbb{1}[D(e_k)\in S_t] \big) \in [0,1], \tag{23}
$$
The threshold ignores the router's background floor.

---

## 7. Claim-level reasoning

### 7.1 Claim parsing

A yes/no question is converted into a DL claim when it matches one of two families of
templates. Otherwise the language model answers alone.

**Existence templates:**
- "Is/Are there (a/an/any) X …?"
- "Does the/this image/picture contain/show/include/have X?"
- "Is X present/visible/in the image?"
- "Does (the) X appear/exist …?"

These give the claim
$$
q = \exists e.\, C(e).
$$

**Abnormality templates.** Each has a polarity $\varpi$:

| Polarity | Templates |
|---|---|
| $\varpi = +1$ | "Is the X abnormal?", "Does the X look abnormal?", "Are there abnormalities in (the patient's) X?", "Are there any abnormalities?" |
| $\varpi = -1$ | "Is the X healthy/normal?", "Does the X look normal/healthy?" |

These give the claim
$$
q = \exists e.\, \mathrm{Abnormality}(e) \sqcap \exists\,\mathit{located\_in}.R,
$$
with $R = \top$ (the whole image) when X is "this image". When both families match,
abnormality claims take precedence.

Only the question sentence, up to the first "?", is parsed. Concepts are matched by longest
lexicon match and must be physical, meaning a descendant of *physical entity* or a category
root. The last matched concept is the claimed one.

### 7.2 Existence claims

The claim score reads the ABox and the T-Box:
$$
s_{\exists}(C) = \hat e(C) - \lambda_c \min_k \mathrm{conflict}(C, e_k), \tag{24}
$$
with the conflict term 0 when there is no entity. $\hat e(C)$ already includes the hierarchy
lift, so a claim about *animal* is supported by a detected *dog*. The conflict term is the
channel through which a disjointness axiom lowers belief. An entity typed with a concept
declared disjoint with $C$ counts against the claim.

### 7.3 Abnormality claims

Let $\mathcal{D}_{\mathrm{abn}} = \{C : C \sqsubseteq^* \mathit{abnormality}\}$ be the
abnormality concepts, and $\mathrm{loc}(C) = \{t : (C \sqsubseteq \exists\,\mathit{located\_in}.t)
\in \mathcal{T}\}$ the locations of $C$. The candidate set for an asked region $R$ is
$$
\mathcal{K}(R) = \Big\{C \in \mathcal{D}_{\mathrm{abn}} \;:\; \exists\, t\in\mathrm{loc}(C):\; t = R \;\lor\; t \sqsubseteq^* R \;\lor\; R \sqsubseteq^* t\Big\}, \tag{25}
$$
and $\mathcal{K}(\top) = \mathcal{D}_{\mathrm{abn}}$. A finding located in a part of $R$
counts ($t \sqsubseteq^* R$). So does a finding located in a region that contains the more
specific asked region ($R \sqsubseteq^* t$, e.g. findings in the *lung* for "the *left lung*").
The abnormality score is
$$
s_{\mathrm{abn}}(R) = \max_{C \in \mathcal{K}(R)} \hat e(C), \tag{26}
$$
and the evidence for the answer "yes" depends on polarity:
$$
e_{\mathrm{yes}} = \begin{cases} s_{\mathrm{abn}}(R) & \varpi = +1 \\ 1 - s_{\mathrm{abn}}(R) & \varpi = -1. \end{cases} \tag{27}
$$
If $\mathcal{K}(R) = \emptyset$ the language model answers alone. The whole decision is
reasoning over the T-Box: subsumption decides *what counts as an abnormality* and role axioms
decide *where it is*.

### 7.4 Fused decision rule

The language model's own belief is its yes/no margin at the first answer token, read before
any other logits processor:
$$
m = \log\sum_{w\in\mathcal{Y}} e^{l_w} - \log\sum_{w\in\mathcal{N}} e^{l_w}, \tag{28}
$$
where $\mathcal{Y}$ and $\mathcal{N}$ are the token ids of *yes* and *no* variants. The claim
evidence ($e = s_\exists$ for existence, $e = e_{\mathrm{yes}}$ for abnormality) is fused
with it by a logistic rule:
$$
P(\text{yes}) = \sigma(a\,m + b\,e + c), \tag{29}
$$
with separate parameters $(a,b,c)$ for existence and abnormality claims. The yes/no logits are
then rewritten so that the argmax follows (29), and no other token is touched:
$$
l'_w = M + \tfrac12\,(a m + b e + c)\;\; (w\in\mathcal{Y}),\qquad
l'_w = M - \tfrac12\,(a m + b e + c)\;\; (w\in\mathcal{N}),\qquad
M = \max_{w\in\mathcal{Y}\cup\mathcal{N}} l_w. \tag{30}
$$
When the image evidence is weak the fitted rule defers to the language model, and when it is
decisive the rule follows it. The balance is learned, not imposed.

### 7.5 Span-level CRD for open generation

At each decode step the top-$K$ candidate tokens are examined. For each candidate that begins
the name of a physical concept $C$, the entity in scope $e_t$ is the entity with the highest
posterior for the last concept asserted in the current mention. The candidate is penalised:
$$
\mathrm{pen}(C) = \gamma_v\,\big[\tau - \hat e(C, e_t)\big]_+ + \gamma_O\,\mathrm{conflict}(C, e_t), \tag{31}
$$
with image-level $\hat e(C)$ and no conflict term when there is no entity in scope. The
penalty is subtracted from the candidate's logit. Two effects follow:

- An object name without visual evidence is suppressed in proportion to its evidence deficit.
- An ontologically impossible re-typing of the current entity (e.g. calling a detected
  *dog* a *vehicle*) is suppressed by the disjointness mass.

Yes/no tokens are exempt. The cost is one gather of at most $K$ entries per step.

---

## 8. Soundness certificate

**Proposition 1 (one-sided soundness).** Let $\mathcal{T}$ be an EL⊥ T-Box whose axioms are
satisfied exactly by the compiled boxes: $\ell_\sqsubseteq(C,D) = 0$ for every $C \sqsubseteq
D$, and $\mathcal{B}(C)\cap\mathcal{B}(D) = \emptyset$ for every declared disjoint pair. If a
projected point $\tilde x$ satisfies
$$
L_C + m\mathbf{1} \;\le\; \tilde x \;\le\; U_C - m\mathbf{1} \qquad (m > 0), \tag{32}
$$
then:
- (i) the assertion $a{:}C$ is consistent with $\mathcal{T}$;
- (ii) $a{:}D$ is entailed for every $D$ with $C \sqsubseteq^* D$;
- (iii) $a{:}E$ is refuted for every $E$ with $\mathrm{Disj}^*(C,E)$.

*Proof sketch.*
- (ii) Containment is transitive: $\mathcal{B}(C) \subseteq \mathcal{B}(D)$ along every chain,
  so $\tilde x \in \mathcal{B}(D)$.
- (iii) If $E$ is disjoint with an ancestor $A$ of $C$, then $\mathcal{B}(C) \subseteq
  \mathcal{B}(A)$ and $\mathcal{B}(A)\cap\mathcal{B}(E) = \emptyset$, so $\tilde x \notin
  \mathcal{B}(E)$.
- (i) The boxes define a model of $\mathcal{T}$ in which $\tilde x$ is an instance of $C$.
  The margin keeps the conclusion stable under perturbations smaller than $m$. $\square$

**Local exact certificate.** In practice fidelity is high but not 1. So instead of assuming
the precondition globally, GROUND *checks it locally* for the closure that matters. An
assertion $(\tilde x_t, C)$ is certified iff all four conditions hold:

1. $\mathrm{sat}(C)$: $C$ is satisfiable;
2. $\min_i \big(\mathrm{off}_{C,i} - |\tilde x_i - \mathrm{cen}_{C,i}|\big) \ge m$ (margin membership, Eq. 32);
3. $\tilde x \in \mathcal{B}(D)$ for every $D \in \mathrm{anc}(C)$ (entailments are realised at the point);
4. $\tilde x \notin \mathcal{B}(E)$ for every $E$ disjoint with some $D \in \{C\}\cup\mathrm{anc}(C)$ (refutations are realised at the point).

Under (1)–(4) the three conclusions of Proposition 1 hold at $\tilde x$ without global
fidelity. The certificate is sufficient, not necessary: a consistent assertion may fail the
margin.

**Certified consistency rate.**
$$
\mathrm{CCR}_{\mathrm{assert}} = \frac{\#\{\text{certified assertions}\}}{\#\{\text{assertions}\}},\qquad
\mathrm{CCR}_{\mathrm{gen}} = \frac{\#\{\text{generations whose every assertion is certified}\}}{\#\{\text{generations}\}}. \tag{33}
$$
Because certification is sufficient, $\mathrm{CCR} \le \mathrm{OCR}$ (§11). The gap between
them measures how much apparent consistency is *verified* rather than merely observed.

---

## 9. Training

### 9.1 Stage 1

Minimise (7) on the training T-Box. Then check the fidelity gate (§4.4) and prune the
downstream training T-Box (§4.4).

### 9.2 Stage 2

**What is trained.** The backbone is frozen, and in the deployed configuration no LoRA adapter
is used. The trainable parameters are:

- the router's low-rank correction, biases and abstention threshold ($A, B, \mathbf{b}, b_\varnothing$);
- the projection $P$ ($W_E$, its LayerNorm, $W_H$);
- the POES step size $\eta_0$.

**What is frozen.** The geometry is frozen for the first $E_f$ epochs. With the deployed
schedule of one epoch and $E_f = 1$, it stays frozen for the whole of Stage 2.

**Training data.** An instruction mixture drawn from the training splits of A-OKVQA,
ScienceQA-IMG, GQA, OK-VQA and MuSLR, disjoint from every evaluation subset.

**Objective:**
$$
\mathcal{L}_2 = \mathcal{L}_{\mathrm{task}} + \rho\,\mathcal{L}_{\mathrm{route}} + \mu\,\mathcal{L}_{\mathrm{member}} + \varepsilon\,\mathcal{L}_{\mathrm{geo}}\,\mathbb{1}[\text{epoch} \ge E_f]. \tag{34}
$$

- **$\mathcal{L}_{\mathrm{task}}$.** Token cross-entropy on the answer, through the integrated
  model (routing, POES and AGCA active).
- **$\mathcal{L}_{\mathrm{route}}$.** Per-position cross-entropy over $N+1$ classes, where
  class $N$ is *null*. Targets are set as follows:
  - Every lexicon mention in the prompt and the answer, found by token-trie longest match and
    including continuation positions, is a positive target for its concept.
  - Stop-listed entries are excluded.
  - A random 25% of the remaining text positions are *null* targets.

  The null logit lives on the standardised scale of (8c), so the cross-entropy trains the
  abstention threshold.
- **$\mathcal{L}_{\mathrm{member}}$.** A hinge that places the corrected point of every routed
  mention inside its concept's box with the certification margin:
  $$
  \mathcal{L}_{\mathrm{member}} = \mathrm{mean}_{t\in\text{mentions}}\;\mathrm{ReLU}\Big(m_0 - \min_i\big(\mathrm{off}_{C_t,i} - |\tilde x_{t,i} - \mathrm{cen}_{C_t,i}|\big)\Big). \tag{35}
  $$
- **$\mathcal{L}_{\mathrm{geo}}$.** Geometry maintenance on sampled axioms, active only after
  unfreezing.

The small parameters $b_\varnothing$ and $\mathbf{b}$ get their own learning rate, without
weight decay. So does the low-rank delta. Everything else uses the base learning rate with a
cosine schedule and warm-up.

### 9.3 Offline signature fit

After Stage 2, the signature tables $(\phi, \psi, \beta)$ of (14) are fitted to the trained
geometry and the closed disjointness indicator (§5.4).

---

## 10. Fitting inference parameters without touching test data

Every quantity chosen after training is fitted on development data:

| Quantity | Fitted on | Criterion |
|---|---|---|
| region layer $L_r$, lens calibration $(a, z_0)$, $\tau_e$ | DEV presence questions on held-out *training-split* images | AUC; logistic NLL; presence F1 at $\max_v$ |
| fusion $(a,b,c)$ and $\lambda_c$ | DEV presence questions (plus adversarial DEV negatives) | logistic NLL; $\lambda_c \in \{0, \tfrac12, 1\}$ by cross-fitted accuracy |
| AGCA $\lambda$, router top-$k$, CRD $\beta_0$, POES scale, S-CRD $(\tau,\gamma_v,\gamma_O)$ | DEV QA and DEV captions | DEV accuracy / caption metrics |
| claim path on/off per image source | that source's DEV questions | DEV accuracy of fused vs LM-only |

**Cross-fitting.** When the evidence head is itself trained, as in domain transfer, the
fusion must be fitted on evidence the head produces for *unseen* images. The training images
are split into $F$ folds by a hash of the image id, and $F$ heads are trained, each without
one fold. Each fold's questions are scored by the head that did not see them. The fusion
parameters are fitted on the pooled out-of-fold rows, and $\lambda_c$ is chosen by
cross-validated accuracy on those rows. The deployed head is trained on all training images.
The fusion feature must be the exact quantity used at inference, including the conflict term
at the chosen $\lambda_c$.

**Test isolation.** The following are never used to select anything:
- test images;
- test questions;
- training rows on images that also occur in a test split.

---

## 11. Metrics introduced or adapted

**Ontological consistency rate.** A generation is consistent when no extracted concept
assertion violates an axiom, for example by asserting two concepts that are disjoint on one
entity.
- $\mathrm{OCR}_{\mathrm{in}}$ checks against the training T-Box. It is circular and is never
  reported alone.
- $\mathrm{OCR}_{\mathrm{held}}$ checks against the held-out axioms (§3.4) and is the primary
  consistency measure.

**Ontology violation count (OVC).** Mean number of violations per generation.

**Geometric fidelity** (§4.4) is reported with every certificate number.

**Certified consistency rate** $\mathrm{CCR}_{\mathrm{assert}}$ and $\mathrm{CCR}_{\mathrm{gen}}$
(§8).

**Axiom-intervention sensitivity (AIS).** Edit one subsumption axiom,
$\mathcal{T}' = \mathcal{T} \setminus \{C\sqsubseteq D\} \cup \{C \sqsubseteq D'\}$, keeping
weights, geometry, image and prompt fixed. Re-derive every logical structure GROUND consumes:
closures, ABox lift, conflicts, claim scores and certificate. Then ask existence questions
about $D$, $D'$ and unrelated concepts $U$ on images whose ABox contains an entity of $C$:
$$
\mathrm{AIS} = \frac{\#\text{changed answers on dependent claims}}{\#\text{changed answers on all claims}},
$$
with chance level equal to the share of dependent claims. A method whose behaviour is
genuinely caused by the ontology changes only the dependent claims.

---

## 12. Controls that isolate the ontology's contribution

1. **Consistently shuffled ontology.** A permutation $\pi$ of the concepts is applied to every
   logic-bearing structure at once: the geometry rows, curvature subtrees and axioms of concept
   $i$ become those of concept $\pi(i)$ ($\mathcal{T}^\pi$). Stage 2 is retrained, and
   inference uses $\mathcal{T}^\pi$ throughout. The graph is intact but its attachment to
   concept names is destroyed ("structure without meaning").
2. **Random geometry.** On the real checkpoint, the boxes, cones and signatures are
   re-randomised at load time. The symbolic T-Box, the lens and the fusion are untouched.
   This separates the contribution of the symbolic reasoning from that of the compiled
   geometry.
3. **Component ablations.** Each removes one inference-time component with everything else
   frozen:
   - the fusion rule, so the LM alone answers claims;
   - POES, with the step scale restored;
   - AGCA, with $\lambda = 0$;
   - S-CRD.
4. **Router-quality probe.** The router's concepts are replaced by gold concepts (oracle) or
   random concepts at inference.

---

## 13. Complexity

Per decode step the following costs apply. $k$ is the number of routed concepts, $\bar a$ the
mean number of active axioms per concept, $r$ the signature rank, $T_v$ the number of visual
keys, $B$ the number of active concept buckets, $K$ the number of span-CRD candidates, and $d$
the manifold width.

| Component | Cost |
|---|---|
| Routing | one $H \times N$ product through the anchored matrix |
| Projection + energy | $O(k\,\bar a\, d_E)$ |
| POES gradient | one backward pass through $P$ and $E_O$ (skipped exactly when the step scale is 0) |
| AGCA | $O(T_v\, r)$ per text query at the AGCA layers, independent of $N$ |
| CRD | $O(B\,\bar a)$ per step, independent of $|\mathcal{W}|$ |
| Span-CRD | $O(K)$ evidence look-ups |
| Claim path | one evaluation of (24) or (26) per question, at the first answer token |
| ABox | built once per image at prefill, from one $T_v \times N$ product; each concept's top-8 cell score is computed once per image and cached |

**Identity path.** When the selected POES scale is 0, (12) is exactly the identity. The
gradient (11) and the visual gate are then skipped. Since the routing and projection
side-effects of the upstream integrated layers are overwritten by the deepest layer before
any reader uses them, only the deepest layer routes and projects. This changes no output: it
removes computation whose result is multiplied by zero.

---

## 14. Default hyperparameters

| Group | Parameter | Value |
|---|---|---|
| Ontology | concepts $N$; disjointness threshold $\theta_{\mathrm{dj}}$; holdout | 30,000; 0.02; 20% |
| Geometry | $d_E = d_H$; subtrees $S$; box temperature $\tau$; $V_{\min}$ | 128; 32; 0.1; $10^{-6}$ |
| Stage-1 loss | $\alpha_1, \alpha_2, \alpha_3, \delta, \nu$ | 1.0, 1.0, 0.5, 0.5, 0.2 |
| Stage-1 optimisation | steps; batch (axioms); LR Euclidean / hyperbolic; phase A share | 100k; 4,096; $10^{-2}$ / $5\cdot10^{-3}$; 60% |
| Gate / pruning | fidelity gate; prune cap per family | 0.95; 5% |
| Router | rank $r_R$; top-$k$; abstention temperature $\tau_a$; null-target share | 64; 8; 0.5; 25% |
| Integration | integrated layers $L_{\mathrm{OMP}}$; AGCA layers; signature rank $r$; AGCA $\lambda$ | last 8; 25, 26; 64; 0.5 |
| CRD | $\beta_0$; $H_0$ | 4.0; median DEV entropy |
| Stage 2 | $\rho, \mu, \varepsilon$; margin $m_0$; LR; epochs; $E_f$; effective batch | 0.5, 3.0, 0.05; 0.10; $2\cdot10^{-5}$ cosine, 3% warm-up; 1; 1; 16 |
| ABox | min entity cells; max entities; conflict floor; pooled top-$v$ | 2; 24; 0.2; 8 |
| Span-CRD | top-$K$; $(\tau, \gamma_v, \gamma_O)$ | 20; DEV-selected |
| Certificate | margin $m$ | 0.05 |
| Precision | all training and inference | bfloat16 (geometry and energies in fp32) |

The quantities fitted on development data (lens calibration, $\tau_e$, fusion parameters,
$\lambda_c$, inference scales) are listed in §10.

---

## 15. Clarifications added in the revision (reviewer round, 2026-09-30)

### 15.1 What a certificate proves, and what it does not

A local certificate (§8) is a statement about **one projected assertion** $(\tilde x_t, C)$: under
conditions (1)–(4) the point lies with margin $m$ inside $\mathcal B(C)$, inside every ancestor box
and outside every box declared disjoint with $C$ or an ancestor. It licenses the three conclusions of
Proposition 1 for that assertion. It does **not** establish that the *set* of assertions a
generation makes about one entity is jointly consistent: two assertions $\mathrm{Dog}(e)$ and
$\mathrm{Vehicle}(e)$ have two different projected points, each of which can satisfy its own
certificate. Generation-level certification therefore adds a **symbolic** step: the certified
assertions of one mention scope (the entity $e_t$ of §5.6, delimited by mention-boundary tokens) are
checked pairwise against $\mathrm{Disj}^*$ under the T-Box; a generation is entity-consistent when no
scope contains a closed-disjoint pair. We report the local assertion rate, the entity-level rate, the
number of generations that pass every local certificate but fail the entity check, and — separately
— the factual accuracy of certified assertions against image annotations, since a visually absent
object can satisfy every geometric condition. Role axioms are not part of the certificate.

**Assumptions of Proposition 1, stated.** (A1) $\mathcal T$ is EL⊥ with atomic fillers and has
passed the satisfiability check; (A2) the boxes realise exactly the axioms in the closure of $C$
(checked locally by (3)–(4), not assumed globally); (A3) the symbolic assertion $a{:}C$ *is* the
routed concept $C$ whose name the decoder completed (assertion confirmation, §5.6), and the
individual $a$ is the mention scope; (A4) the projected point used for the check is the one the
decoder used ($\tilde x_t = P(h'_t)$). Under (A1)–(A4) the proof sketch of §8 goes through; the
margin gives stability to perturbations of $\tilde x_t$ smaller than $m$, nothing more.

### 15.2 The existence score, and unknown versus false

Eq. (24) mixes the image-level evidence $\hat e(C)$ with the *minimum* conflict over all entities,
so a conflicting supporting entity can be masked by an unrelated conflict-free one. The revision
evaluates the entity-coherent alternative
$$
s^{\mathrm{ent}}_{\exists}(C) = \max\Big(\max_k\big[q(C\mid e_k) - \lambda_c\,\mathrm{conflict}(C,e_k)\big],\;
\mathrm{pooled}(C) - \lambda_c\,\mathrm{conflict}(C, e^*)\Big),
$$
where $\mathrm{pooled}(C)$ is the top-8-cell fallback of Eq. (22) and $e^*$ is the entity with the
highest $q(C\mid e_k)$ (conflict 0 without entities), so evidence and conflict always refer to the
same entity. The choice between (24) and $s^{\mathrm{ent}}_{\exists}$ is made on development data
only. **Which operations are logical and which are evidential.** Subsumption closure, the
disjointness oracle, satisfiability, the hierarchy lift's *direction* (evidence for $C$ counts for
every $D \sqsupseteq^* C$) and the located-in matching of §7.3 are symbolic entailment over the
T-Box. Cell posteriors, the max/mean aggregations, the conflict mass and the logistic fusion are
graded evidence. Absence of evidence is *unknown*, not *false*: a concept outside $\mathcal T_I$
has $\hat e(C) = $ pooled evidence (small, not zero), the claim path never asserts $\neg C(e)$, and
a "no" answer is a decision of the fused rule, not a refutation.

### 15.3 Roles

Role axioms enter the geometry through a single translation per role (Eq. 4). This realises
$C \sqsubseteq \exists r.D$ as "the translated box of $C$ lies inside $\mathcal B(D)$", which cannot
represent two disjoint fillers of the same role for one concept ($C \sqsubseteq \exists r.D$,
$C \sqsubseteq \exists r.E$, $D \sqcap E \sqsubseteq \bot$); such triples are counted in the
ontology audit and are the fragment the geometry approximates rather than realises. Role axioms
are not in the POES energy (Eq. 10 has subsumption and disjointness terms only), not in the
certificate, and enter inference only through the located-in matching of abnormality claims
(§7.3). The paper's relational claims are limited to these uses.

### 15.4 The pullback gradient and the routing assumption

In Eq. (11) the routing distribution $r_t$ and the active axiom set $\mathcal A_t$ are computed from
$h_t$ and then **held fixed**; the gradient is taken with respect to $h_t$ through the projection
$P$ and the energy only, so it contains no $\nabla_{h_t} r_t$ term. In Stage 2 the step is
differentiated through (second-order, `create_graph`) so that $\eta_0$, the router delta and the
projection receive gradients from the task loss; at inference the selected scale is zero and the
step is the identity.

### 15.5 Satisfiability

The satisfiability test of §2.1 checks declared disjointness among reflexive ancestors. In EL⊥ with
existential restrictions unsatisfiability also propagates through fillers ($C \sqsubseteq \exists
r.D$ with $D$ unsatisfiable). The audit computes the fixed point of both propagations on the
validated T-Box and reports the count; the ontology is used only after this count is zero.

### 15.6 Held-out axioms

A held-out axiom is only informative if $\mathcal T_{\mathrm{train}}$ does not entail it. The audit
tests every held-out axiom against the EL⊥ closure of $\mathcal T_{\mathrm{train}}$ (transitive
subsumption, inherited roles, disjointness through ancestors) and excludes the entailed ones from
the activated-held-out evaluation; the counts are reported. At inference the model loads
$\mathcal T_{\mathrm{train}}$ only, so closure, the disjointness oracle, the ABox lift and the
attention signatures never consult $\mathcal T_{\mathrm{held}}$.
