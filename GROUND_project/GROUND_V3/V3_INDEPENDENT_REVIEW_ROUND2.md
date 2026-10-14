# Independent review of GROUND V3 — round 2 (revised PDF, 2026-10-14 ≈09:10 UTC)

Second-round review by a fresh independent reviewer agent (read the PDF, LaTeX, result JSON, protocol, code; re-ran the 37 tests; recomputed derived quantities). Recorded in substance.

## Scores (ARR)
- Soundness 3.5 — pre-registered claims supported, numbers match the JSON exactly, Theorem 4 now matches the code, losses reported; held back by the no-CoT reasoning-only baseline and by the abstract attributing gains to *exactness*.
- Excitement 2.5 — careful, honest, credible certificate/closure story; accuracy matched or exceeded by WMC and acquisition by information gain; COCO templates with nonce names.
- Overall 3.0 (solid Findings, borderline main). Confidence 4.

## Round-1 points
Addressed: WMC baseline; information-gain/uncertainty orders; Theorem 4 vs verifier (UNKNOWN self-contained, independent closure hash); Lemma 3 wording + fallback rate; measured cost incl. online acquisition; proofs in the appendix; related work; MLLM-only result; 799; "31%"; timings; "reproduces exactly" qualified; table labels/†; figures; page limit.
Partly: by-construction concern (abstract still said "exact"); B2 category mismatch (reframed as NL mode); ecological validity (disclosed only); V2 referent / "internal review" phrase.
Not addressed: B2 on PartialMix; non-Qwen model.

## Remaining weaknesses (as raised) → response
1. Distinctive components (exactness, band, proof-guided order) do not drive accuracy; abstract overclaims → **fixed in text**: abstract/contributions now say gains come from symbolic evaluation of compiled definitions and that exactness, band and order contribute guarantees, not accuracy.
2. Reasoning-only baseline weak (no CoT, raw rules on Bool-V3) → **new run**: Qwen2.5-32B with chain-of-thought over the *compiled* definition + our leaf decisions (`oc_v3_reason_cot.py`, 400-question TEST subsets per benchmark); scoring and prompt format disclosed in §5 and the appendix.
3. Pre-registered band grid cannot represent the best operating point → **new analysis** (`v3_posthoc4.py`): unrestricted grid (PartialMix 96.0, Bool-V3 89.1) and a determinacy + WMC hybrid that keeps every determinate answer and resolves UNKNOWN with WMC (PartialMix 96.3, Δ −1.9 [−3.4, −0.6]; Bool-V3 91.4).
4. Gold shares the system's semantics → **stated plainly** in §4.
5. Ecological validity → **partial**: misleading-real-name variant of Bool-V3 run with B0/B1/B1-c and GROUND (renaming invariance verified); human-authored ontologies/user study still not available (limitation; not fabricated).
6. B2 on PartialMix; non-Qwen model → **not done** (only Qwen models available locally; recorded as limitations).
7. Abstract quoted 46.2–53.2 while (a) 59.1 → **fixed** (46.2–59.1).
8. Tampering not run on V3 TEST → **new**: all tampered decisions (YES/NO and UNKNOWN), scores and closure definitions rejected on V3 TEST (`v3_posthoc4.json`).
9. Mixed subset sizes → **fixed**: every exploratory row reports n and GROUND-ONTO V3 on the same questions.
Presentation: "internal review" phrase removed; "entirely" reworded; 799/subset wording fixed in Limitations; p-value wording "≤ 10⁻⁴"; typographic minus and consistent two-decimal Δ in tables; shorter row labels.

## Reviewer's view of what 4.5 would need
Human-authored ontologies with human three-state gold; real/misleading names on V3 (now partially done); an NL-to-ontology setting run by GROUND itself; a result where the semantics wins over WMC on something that matters (the hybrid now shows determinacy + probability is best on PartialMix); stronger non-Qwen competitors; acquisition with genuinely expensive evidence. The reviewer expected ≈3.5 even with the cheaper items.
