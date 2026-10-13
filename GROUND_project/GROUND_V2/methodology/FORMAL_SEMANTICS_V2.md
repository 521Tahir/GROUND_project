# GROUND-ONTO V2 — formal semantics

Implementation: `GROUND_V2/code/ground_onto/` (`semantics.py`, `compiler.py`, `decide.py`, `certificate.py`). Tests: `GROUND_V2/code/tests/test_ground_onto_v2.py`.
Every statement here corresponds to code; the proofs are in MATHEMATICAL_PROOFS_V2.md.

## 1. Vocabulary and ontology language
- **Leaves.** `V` is a finite set of groundable atomic classes (80 COCO classes; 866 LVIS classes). Axiom (A0): leaves are pairwise disjoint, `c ⊓ c' ⊑ ⊥` for `c ≠ c'`.
- **User names.** `N_u` is the set of user concept names, disjoint from `V`. Only names in `N_u` can be renamed; leaves are fixed.

**Definition 1 (object concepts).** A definition of `Q ∈ N_u` is a finite list of axioms:
- one or more union axioms `Q ⊒⊑ C_1 ⊔ … ⊔ C_n`, with `C_i ∈ V ∪ N_u ∪ X`;
- optionally `remove(Q, R)` and `add(Q, A)`, with `R, A ⊆ V`.

Here `X` is the set of *external* names, which are neither leaves nor defined. Several union axioms of one concept are combined by union. The intended reading is `Q ≡ ((⊔_axioms ⊔_i C_i) ⊓ ¬⊔R) ⊔ ⊔A`.

**Definition 2 (scene concepts).** `S ∈ N_u` is defined by a formula `φ ::= has(C) | ¬φ | φ ∧ … ∧ φ | φ ∨ … ∨ φ | scene(S')`.
- `C` is an object concept or a leaf, and `has(C)` holds in image `I` iff some instance of some class in `L(C)` is present.
- In DL terms, `has(C) = ∃contains.C` on an image individual.
- Scene references must be acyclic.

**Definition 3 (compiler statuses).** The compiler assigns each concept one of three statuses:
- **ok:** the extension over `V` is fully determined.
- **partial:** an external name occurs (transitively), so `L(Q)` is a lower bound and the missing operands are recorded.
- **rejected:** the input is outside the *implemented* fragment or cannot be evaluated. This covers:
  - a cycle;
  - `A ∩ R ≠ ∅`;
  - an edit operand outside `V`;
  - an unknown rule type;
  - no union axiom;
  - `has()` applied to a scene concept;
  - an empty connective;
  - dependence on a rejected concept.

  "Rejected" is a property of the implementation, **not** a claim of logical inconsistency. For example, a cyclic definition `x ≡ y ⊔ l, y ≡ x` is satisfiable in DL, and `add(Q,{c}) ∧ remove(Q,{c})` is a contradictory *edit request*, not an unsatisfiable TBox. The reason string records which case applies.

**Compiled extension.** For ok/partial object concepts, `L(Q) = (⋃_{axioms} ⋃_i L(C_i) \ R) ∪ A`, with:
- `L(c) = {c}` for `c ∈ V`;
- `L(x) = ∅` (and `x` recorded as missing) for `x ∈ X`.

For scene concepts, the compiler returns a *leaf-level formula*: `has(C)` becomes `OR_{c ∈ L(C)} leaf(c) ∨ OR_{x ∈ missing(C)} missing(x)`, and `scene(S')` is replaced by the formula of `S'`.

## 2. Four layers of a decision
- **L1 Visual evidence.** `p(c, I) ∈ [0,1]`, or ⊥ (no evidence). `p` is a DEV-calibrated probability with provenance (source, model, threshold, ontology version).
- **L2 Leaf decisions.** `δ(c, I) = T` if `p > τ_hi`, `F` if `p ≤ τ_lo`, and `U` if `τ_lo < p ≤ τ_hi` or there is no evidence. Without an abstention band, `τ_lo = τ_hi = τ`. Missing operands are always `U`.
- **L3 Interpretation.** The compiled formula of `Q`. An object concept is an `OR` over its leaves and missing operands.
- **L4 Evaluation.** Three-valued, `T/F/U → YES/NO/UNKNOWN`, defined next; a rejected concept gives REJECTED.

**Definition 4 (exact three-valued value — the V2 primary semantics).** For a leaf-level formula `f` and decisions `δ`, let `Comp(δ)` be the set of all two-valued completions that keep every T/F decision and assign T or F to every U leaf and every missing operand. Then:
- `val(f, δ) = T` iff `f` is true under every completion;
- `val(f, δ) = F` iff `f` is false under every completion;
- `val(f, δ) = U` otherwise.

This is the supervaluation semantics.

**Implementation of Definition 4** (`decide.eval3`):
- First compute the strong Kleene value `K(f, δ)` (truth tables in `semantics.py`). If it is T or F, return it.
- If `f` is *unate* (no leaf occurs both positively and negatively), return `K(f, δ)`, because Kleene is exact on unate formulas (Prop. 8c).
- Otherwise enumerate the completions of the undetermined leaves, if there are at most 16 of them. With more than 16, fall back to `K`, which is sound but may return U too often; this never happened in our data.

Every flat object concept is unate, so for flat concepts V2 is Kleene evaluation.

**Single semantics.** The same `val` is used for:
- primary accuracy, with complete evidence (no U leaves);
- missing-evidence experiments;
- sequential evaluation;
- certificates.

V1's min/max (Gödel) scoring of probabilities is **not** used for decisions in V2. It remains available as a ranking score, and the two are compared empirically (M3 experiment).

## 3. Certificates (Definition 5)
A certificate for `(Q, I)` records:
- the ontology version (a hash of the definitions);
- the compile status;
- the answer;
- for **YES/NO**, a minimal partial assignment `W` (a set of leaf decisions with score, source and threshold) such that `val(f, W) = answer`;
- for **UNKNOWN**, the undetermined leaves and missing operands, plus two completions, one making `f` true and one making it false;
- for **REJECTED**, the reason.

`verify` re-derives `f` from the raw definitions, without using the compiler. It checks that:
- the ontology hash matches;
- each certified leaf decision matches the decision store;
- `val(f, W)` equals the answer, or, for UNKNOWN, the two completions give T and F and fill only undetermined leaves.

A certificate proves that the answer follows from the stated ontology version and the stated leaf decisions. It does **not** prove that the image contains the object.

## 4. Incremental updates (Definition 6)
An edit sets or deletes one definition. The compiler recompiles only the reverse-dependency closure `R(Q)` of the edited concept. Cached leaf decisions are keyed by `(image, leaf, evidence source, calibration version)`, so an ontology edit never invalidates them. Only an edit that introduces a new leaf requires new visual evidence for that leaf.

## 5. Gold answers and evaluation
Under exhaustive labels (COCO), the gold answer for `Q` on `I` is the two-valued value of `f` with `z(c, I)` for every leaf.
- For a **partial** concept, this is the gold of the *groundable restriction* (the CLOSED reading).
- The **OPEN** reading's correct output is YES if some member is present, and UNKNOWN otherwise.

Accuracy is computed against the reading stated in each table.
