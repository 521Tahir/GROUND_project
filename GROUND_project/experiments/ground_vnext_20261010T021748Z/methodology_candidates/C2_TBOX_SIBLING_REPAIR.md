# C2 — T-Box-defined repair of detected hallucinations

**Problem.** Deleting a detected hallucinated mention (generic self-verification) lowers CHAIR but also lowers object recall and can damage text.
**Proposal.** For a mention C whose verifier margin is below the cutoff, search the T-Box repair set R(C) = siblings of C (concepts sharing a parent) and
replace C by argmax_{D ∈ R(C)} m(D) if m(D) > 0 (a misidentification correction); otherwise delete. The ontology defines the hypothesis space of corrections;
a shuffled ontology yields wrong candidates (control).
**Falsifiable prediction.** Among hallucinated mentions, the fraction whose best verified T-Box sibling is a gold object of the image is materially larger
than with shuffled siblings, and larger than among gold mentions (where repair would be harmful).
**Upper bound known before the run.** Only 67 of the first 141 hallucinated mentions have any COCO-level sibling in the T-Box; the most frequent
"hallucination" ('orange', 19/141) is mostly a colour word, which no sibling repair addresses.
**Status.** Stage A diagnostic VNA2 (DEV), chained after VNA1.

**RESULT.** A2 (analysis set): 39/250 hallucinations have a verified gold T-Box sibling vs 17/250 shuffled — PROMOTED. B1 (selection set, n=300): repair fires only 2-8 times; criteria fail (recall gain +0.49 pp [+0.10, +0.96] < +0.5; shuffled repair ≥ real). **REJECTED.**
