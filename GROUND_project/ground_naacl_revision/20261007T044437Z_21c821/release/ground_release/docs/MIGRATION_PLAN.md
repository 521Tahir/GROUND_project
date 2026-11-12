# Migration: v1 code → METHODOLOGY v2.0.0

Work top to bottom. The three ⚠️ items are **correctness** fixes — the paper's claims are
false without them, not merely weaker. Prefer surgical edits to rewrites; preserve working
structure. Update `docs/METHODOLOGY.md` and commit together (rule R5).

## Step 1 — Inventory (do this before editing anything)

Map the existing tree and record it in `docs/DECISIONS.md`:

- Where is the box/cone geometry defined? Which loss functions exist?
- Where is the concept router? What is `N` (concept vocabulary size) in practice?
- Is AGCA materializing a dense concept-compatibility matrix? At what `N`?
- Does CRD loop over the full vocabulary per decoding step?
- What dtype is training in? (If fp16 → this is the underflow root cause.)
- What does the evaluation harness do with MMMU answer options? **Start here.**

## Step 2 — ⚠️ Disjointness loss (METHODOLOGY §3.3)

Replace the product-over-dimensions form with the log-volume form (Eq. 4).
The old form cannot reach zero and underflows in high dimension, so the disjointness
constraint was inactive after roughly the first epoch.

- Add `V_min = 1e-6` floor.
- Add the R6 gradient test **first**, watch it fail on the old code, then fix. That ordering
  proves the test actually detects the bug.
- Switch training to bf16.

## Step 3 — ⚠️ AGCA factorization (METHODOLOGY §5)

- Enforce top-`m` sparsity on `p_j` (v1 likely used a full softmax).
- Replace dense `K` construction with a gather over the `km` needed pairs.
- Add rank-`r` signatures `φ(C)`, precomputed offline from the compiled geometry; keep the
  exact-sparse path behind a flag so E12 can measure approximation error.
- Assert at startup that no tensor of size `N²` is ever allocated.

## Step 4 — ⚠️ CRD bucketing (METHODOLOGY §6)

- Build the static token→concept bucket map once at load; persist it beside the checkpoint.
- Compute `V` per bucket per step, broadcast to member tokens; `V = 0` outside the lexicon.
- Add entropy-gated `β_t` (Eq. 18); compute `H₀` as the median dev-set entropy, once, and
  store it in the checkpoint. Keep fixed-`β` behind a flag for the E10 schedule ablation.
- Benchmark: per-step overhead must be flat in `|V|`. If it is not, the bucketing is not wired in.

## Step 5 — Geometry additions

- Per-subtree learnable curvature `c_s = softplus(γ_s)`, `S = 32`, partition at depth 3.
- Switch hyperbolic parameters to `geoopt.RiemannianAdam`. Plain Adam on Poincaré
  coordinates is incorrect.
- Add `L_neg` negative sampling if absent — without it the geometry collapses to
  space-filling boxes and every constraint becomes trivially satisfied.
- Raise `d_E = d_H` to 128.

## Step 6 — Certificate and metrics

- Implement the Proposition 1 margin check and `CCR`.
- Implement geometric fidelity; **hard-gate stage 2 at ≥ 0.95**.
- Implement the stratified 20% axiom holdout (whole disjointness families and role
  signatures, not a random scatter — random holdout leaks via transitive closure) and `OCR-held`.
- Audit the violation extractor: if baselines score ~99 on OCR it is under-detecting.

## Step 7 — Infrastructure

- `scripts/env.sh`; Ceph symlink; move all checkpoints/data/logs off `/home`.
- `scripts/gpu_queue.py` with GPU pinning to 5–9, OOM retry, per-run manifests.
- `run_manifest.json` on every run: git SHA, dirty flag, resolved config, seed, GPU,
  dataset checksums, package versions, timings, output paths.
- `verify_results.py` and `render_results.py`. Add `verify_results.py --strict` as a
  pre-commit hook.

## Step 8 — Evaluation harness (rule R3: fix for all methods at once)

- Fix MMMU answer parsing. Confirm no model scores below chance.
- Confirm each backbone's own chat template is used — a template mismatch costs several
  points and will be silently attributed to the method.
- Add POPE adversarial split, CHAIR, AMBER, MMHal.
- Freeze the harness afterwards. Every later change goes in `docs/HARNESS_CHANGELOG.md`
  with its rationale, and every affected method is re-run.

## Step 9 — Verify migration

`pytest tests/ -q` green, then re-run E02. Published numbers must reproduce within ~2 points
**before** any GROUND result is trusted.
