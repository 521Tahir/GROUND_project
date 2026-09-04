# GROUND — Results (generated; do not edit)
_rendered 2026-09-04T20:56:46.041539+00:00 from /ceph_data/tahirahmad/GROUND_v2/results_

## DIAG

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| diag_agca | accuracy=48.33±0.00 | 1 | 300 | parse_fail_rate=0.0±0.0 |
| diag_crd | accuracy=46.33±0.00 | 1 | 300 | parse_fail_rate=0.0±0.0 |
| diag_crdompagca | accuracy=48.67±0.00 | 1 | 300 | parse_fail_rate=0.0±0.0 |
| diag_full | accuracy=46.33±0.00 | 1 | 300 | parse_fail_rate=0.0±0.0 |
| diag_nolora | accuracy=62.00±0.00 | 1 | 300 | parse_fail_rate=0.0±0.0 |
| diag_omp | accuracy=49.33±0.00 | 1 | 300 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| diag_nolora | accuracy=84.33±0.00 | 1 | 300 | f1_adversarial=73.7±0.0; f1_popular=88.0±0.0; f1_random=83.5±0.0; parse_fail_rate=0.0±0.0 |

## E02

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| internvl2_5_8b | accuracy=62.00±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| llava_1_5_7b | accuracy=58.90±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| llava_next_7b | accuracy=64.00±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=57.80±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |

### mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| internvl2_5_8b | accuracy=56.43±0.00 | 1 | 847 | parse_fail_rate=0.0±0.0 |
| llava_1_5_7b | accuracy=36.13±0.00 | 1 | 847 | parse_fail_rate=0.0±0.0 |
| llava_next_7b | accuracy=37.90±0.00 | 1 | 847 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=52.66±0.00 | 1 | 847 | parse_fail_rate=0.9±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| internvl2_5_8b | accuracy=89.30±0.00 | 1 | 1000 | f1_adversarial=85.5±0.0; f1_popular=89.0±0.0; f1_random=93.9±0.0; parse_fail_rate=0.0±0.0 |
| llava_1_5_7b | accuracy=85.80±0.00 | 1 | 1000 | f1_adversarial=78.3±0.0; f1_popular=84.8±0.0; f1_random=89.7±0.0; parse_fail_rate=0.0±0.0 |
| llava_next_7b | accuracy=88.00±0.00 | 1 | 1000 | f1_adversarial=83.9±0.0; f1_popular=86.2±0.0; f1_random=90.4±0.0; parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=86.40±0.00 | 1 | 1000 | f1_adversarial=82.0±0.0; f1_popular=84.1±0.0; f1_random=88.0±0.0; parse_fail_rate=0.0±0.0 |

### scienceqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| internvl2_5_8b | accuracy=98.50±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| llava_1_5_7b | accuracy=64.64±2.04 | 2 | 1000 | parse_fail_rate=0.0±0.0 |
| llava_next_7b | accuracy=71.00±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=87.90±0.00 | 1 | 1000 | parse_fail_rate=0.1±0.0 |

## E03

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | chair_s=32.60±0.00 | 1 | 500 | chair_i=16.4±0.0; ocr_in=27.0±0.0; ovc_in=187.2±0.0; ocr_held=99.8±0.0 |
| qwen2_5_vl_7b | chair_s=33.40±1.91 | 3 | 500 | chair_i=16.8±0.7; ocr_in=31.4±1.1; ovc_in=156.3±2.8; ocr_held=99.5±0.2 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=86.12±2.53 | 4 | 1000 | f1_adversarial=84.7±2.2; f1_popular=86.3±1.8; f1_random=88.9±1.1; parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=87.58±0.82 | 5 | 1000 | f1_adversarial=86.3±2.8; f1_popular=85.8±1.5; f1_random=87.0±1.4; parse_fail_rate=0.0±0.0 |

## E04

### aokvqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=81.63±1.56 | 3 | 1000 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=88.50±0.28 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=49.80±4.62 | 4 | 1000 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=60.22±1.38 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=47.50±1.24 | 3 | 847 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=52.66±0.00 | 5 | 847 | parse_fail_rate=0.9±0.0 |

### okvqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=58.89±4.01 | 3 | 1000 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=71.05±2.69 | 4 | 1000 | parse_fail_rate=0.0±0.0 |

### scienceqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=83.70±1.45 | 4 | 1000 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=88.16±1.42 | 5 | 1000 | parse_fail_rate=0.1±0.1 |

## SMOKE

### mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| qwen2_5_vl_7b | accuracy=50.00±0.00 | 1 | 18 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_smoke | accuracy=75.00±0.00 | 1 | 20 | f1_adversarial=66.7±0.0; f1_popular=80.0±0.0; f1_random=50.0±0.0; parse_fail_rate=0.0±0.0 |
