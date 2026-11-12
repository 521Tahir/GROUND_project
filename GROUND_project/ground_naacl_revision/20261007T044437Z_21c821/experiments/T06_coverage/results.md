# T06 verification coverage (Table 6)

| Diagnostic | Rate (%) mean ± SD | n runs | n n/a | numerator / denominator (per run) |
|---|---|---|---|---|
| Nonempty extraction C_ext | 100.0 ± 0.0 | 5 | 0 | 200/200 ; 200/200 ; 200/200 ; 200/200 ; 200/200 |
| Assertion linking C_link | 100.0 ± 0.0 | 5 | 0 | 4065/4065 ; 3972/3972 ; 4097/4097 ; 4095/4095 ; 4209/4209 |
| Response eligibility C_elig | 100.0 ± 0.0 | 5 | 0 | 200/200 ; 200/200 ; 200/200 ; 200/200 ; 200/200 |
| Local pass P_local | 1.9 ± 0.6 | 5 | 0 | 78/4065 ; 84/3972 ; 44/4097 ; 109/4095 ; 67/4209 |
| Eligible joint pass P_joint|elig | 0.0 ± 0.0 | 5 | 0 | 0/200 ; 0/200 ; 0/200 ; 0/200 ; 0/200 |
| All-response joint pass P_joint,all | 0.0 ± 0.0 | 5 | 0 | 0/200 ; 0/200 ; 0/200 ; 0/200 ; 0/200 |

- Aggregation rule: per-run rates (each run = 200 COCO val2014 captions, max 256 new tokens, seed = Stage-II training seed 0-4, config A env gx23s_frozen_config_A), then mean ± sample SD over the 5 runs; zero-denominator runs would be excluded and counted as n/a (none here).
- LINKING RULE DISCLOSURE: the deployed certificate path links every completed assertion to the entity with maximal cached evidence for the current concept (ground/modules/scrd.py::_entity_in_scope; no score or separation threshold, no abstention). Hence R = A whenever the image ABox is non-empty and C_link = 100% is a property of the deployed linker, not evidence of linking precision. The manuscript's §III-E-b description (attention-scored link with development-selected score/separation thresholds) is NOT what the released code implements; see ISSUE I21.
- P_local = N_local / R (per-assertion local checks passed over linked assertions; equals the certified-assertion rate CCR_assert at margin m=0.05). P_joint,all = 0 in every run: joint verification additionally requires ALL local checks of a response to pass (Eq. 17), which never happens at CCR ≈ 2%; N_symbolic_fail counts responses whose accumulated per-entity assertion sets are jointly unsatisfiable under T_train (24-45 of 200).
- Per-run numerators/denominators are preserved in metrics.csv.
