# E4 — POES training × inference factorial

```
Arm                                                                   POPE acc           POPE-A F1            CHAIR_s↓            CHAIR_i↓ OCR-in (legacy ckr)          CCR_assert
train-ON / infer-OFF (deployed, eta=0)                             90.0±0.7(5)         88.3±2.2(5)         32.8±1.7(5)         17.8±0.9(5)         46.4±2.1(5)          1.9±0.6(5)
train-ON / infer-ON (eta x1, v4.2.7)                               89.9±0.8(3)         87.6±2.6(3)         32.5±2.1(3)         18.2±1.5(3)         48.2±2.3(3)                 n/a
train-ON / infer-ON (eta x1, legacy v4.2.5, E21)                   89.3±0.7(3)         88.0±2.3(3)         34.3±2.0(3)         17.5±0.5(3)         42.7±1.8(3)          2.5±0.5(3)
train-OFF / infer-OFF                                              90.0±0.9(3)         87.9±3.0(3)         32.9±0.8(3)         17.9±0.9(3)         46.7±1.6(3)          2.0±0.6(3)
train-OFF / infer-ON (DEV-selected eta multiplier)                 89.8±1.1(3)         87.7±3.0(3)         31.7±1.7(3)         18.1±0.9(3)         45.1±1.3(3)          2.2±0.2(3)

DEV step-size sweep (presence_dev n=600, train-OFF ckpts): eta0.25: 94.22±0.96 (n=3); eta0.5: 94.22±0.98 (n=3); eta0: 94.22±0.96 (n=3); eta1: 94.17±1.04 (n=3); eta2: 94.33±1.09 (n=3)

POES step statistics (E47 protocol; eta x1):
  ground_e4_poesoff_s0: n_mentions=865, cos_mean=0.9989, cos_p05=0.9988, rel_step_mean=0.04707, rel_step_p95=0.05001, box_energy_before_mean=0.9723, box_energy_after_mean=0.8152, frac_energy_decreased=0.9873
  ground_e4_poesoff_s1: n_mentions=890, cos_mean=0.9989, cos_p05=0.9988, rel_step_mean=0.04651, rel_step_p95=0.05, box_energy_before_mean=1.149, box_energy_after_mean=0.9576, frac_energy_decreased=0.9933
  ground_e4_poesoff_s2: n_mentions=867, cos_mean=0.9989, cos_p05=0.9988, rel_step_mean=0.04606, rel_step_p95=0.05, box_energy_before_mean=1.05, box_energy_after_mean=0.8706, frac_energy_decreased=0.9839
  ground_gx23_s0: n_mentions=865, cos_mean=0.999, cos_p05=0.9987, rel_step_mean=0.04412, rel_step_p95=0.0503, box_energy_before_mean=0.8758, box_energy_after_mean=0.7545, frac_energy_decreased=0.985
```

Matched: same Stage-II data, objectives (task CE + routing CE + membership hinge), budget and backbone; the only difference is whether the POES step is applied during training (train-ON differentiates through it). Infeasibility note: a train-OFF checkpoint has an untrained step size (eta_init = 0.05), so the infer-ON arm uses a DEV-selected multiplier of that value — not a trained scale.
