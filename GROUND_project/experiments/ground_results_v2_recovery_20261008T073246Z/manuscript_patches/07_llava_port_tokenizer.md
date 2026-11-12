# Patch 07 — Second backbone (LLaVA-1.5) rows: port defect — CORRECTNESS FIX (Table VI / §V generality / Limitations)
Evidence: results/E9v2_interface_check (index keys 2 -> 3,930 after the fix), issue V2-17, tests/recovery/test_first_token_index.py.
In the released code the concept-name first-token index was built from tokenizer(' ' + name); under LLaVA's SentencePiece tokenizer this
yields ['▁', '▁name'], so all 30k concepts shared the first token '▁'. Consequences on LLaVA: the span-level decoder constraint never found
a candidate, assertions were never confirmed (no certificate pairs, no CRD prefix), and only the lens-based claim fusion was active. The
reported 'LLaVA + GROUND' caption rows therefore measure the backbone (identical CHAIR 48.9 / 49.1), not a transfer of the mechanism.
Manuscript: label the existing LLaVA caption rows as 'released code (decoder constraint inert on this tokenizer)'; report the corrected
LLaVA rows from the confirmation stage separately; state the fix in the reproducibility notes. The transfer claim is open until then.

UPDATE (confirmation, val2014 n=500 x 3 seeds): with the index fixed, the locked conflict-only variant produces captions byte-identical to the
released LLaVA+GROUND run (paired deltas 0.0 on 1,500 captions) and ties the LLaVA backbone on CHAIR/recall/F1; the legacy absence penalties,
once active, also tie the backbone. The entity-scoped conflict path never activates on LLaVA (no confirmed assertions), so Table VI must say
that the decoder constraint has no measurable effect on this backbone and that cross-backbone transfer of the mechanism is not established.
