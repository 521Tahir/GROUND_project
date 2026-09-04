# GROUND — Results (generated; do not edit)
_rendered 2026-09-04T14:16:09.074863+00:00 from /ceph_data/tahirahmad/GROUND_v2/results_

## E02

### gqa
| model | accuracy (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| internvl2_5_8b | 62.00±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| llava_1_5_7b | 58.90±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| llava_next_7b | 64.00±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | 57.80±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |

### mmmu
| model | accuracy (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| internvl2_5_8b | 56.43±0.00 | 1 | 847 | parse_fail_rate=0.0±0.0 |
| llava_1_5_7b | 36.13±0.00 | 1 | 847 | parse_fail_rate=0.0±0.0 |
| llava_next_7b | 37.90±0.00 | 1 | 847 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | 52.66±0.00 | 1 | 847 | parse_fail_rate=0.9±0.0 |

### pope
| model | accuracy (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| internvl2_5_8b | 89.30±0.00 | 1 | 1000 | f1_adversarial=85.5±0.0; f1_popular=89.0±0.0; f1_random=93.9±0.0; parse_fail_rate=0.0±0.0 |
| llava_1_5_7b | 85.80±0.00 | 1 | 1000 | f1_adversarial=78.3±0.0; f1_popular=84.8±0.0; f1_random=89.7±0.0; parse_fail_rate=0.0±0.0 |
| llava_next_7b | 88.00±0.00 | 1 | 1000 | f1_adversarial=83.9±0.0; f1_popular=86.2±0.0; f1_random=90.4±0.0; parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | 86.40±0.00 | 1 | 1000 | f1_adversarial=82.0±0.0; f1_popular=84.1±0.0; f1_random=88.0±0.0; parse_fail_rate=0.0±0.0 |

### scienceqa
| model | accuracy (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| internvl2_5_8b | 98.50±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| llava_1_5_7b | 64.64±2.04 | 2 | 1000 | parse_fail_rate=0.0±0.0 |
| llava_next_7b | 71.00±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | 87.90±0.00 | 1 | 1000 | parse_fail_rate=0.1±0.0 |

## SMOKE

### mmmu
| model | accuracy (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| qwen2_5_vl_7b | 50.00±0.00 | 1 | 18 | parse_fail_rate=0.0±0.0 |

### pope
| model | accuracy (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_smoke | 75.00±0.00 | 1 | 20 | f1_adversarial=66.7±0.0; f1_popular=80.0±0.0; f1_random=50.0±0.0; parse_fail_rate=0.0±0.0 |
