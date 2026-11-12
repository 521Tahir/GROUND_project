# Patch 04 — Caption path order dependence (Methods §III-E S-CRD / Limitations / reproducibility statement) — CORRECTNESS FIX
Evidence: results/P1_determinism/configB_reset0 + configB_reset1 (24 DEV images x 4 passes); e3_restoration_audit.json.
Finding: the bucketed CRD's entity-scope state (_in_mention, _cur_concept, mention_id) persisted across generate() calls in the released
code, so the S-CRD entity lookup at the start of a caption could use the previous image's last mention. Same-order repeats were identical
for 21/24 images; reversing the image order changed 14/24 captions (median first divergence at word 4). Resetting the state per generation
makes the path byte-deterministic (24/24 on repeat, reversed order and deterministic-kernel settings).
Manuscript: (i) state in Methods that mention scope is reset per generation (new variant); (ii) in the reproducibility statement, note
that the previously reported config-B caption scores were produced in a fixed image order and that the corrected path's scores are
reported separately (same checkpoints, inference-only fix); (iii) the earlier E3 caption-change rates (61.6% / 23.2% with a 13.7% unchanged
floor) are superseded by the rerun with the reset.
