# GROUND — Results (generated; do not edit)
_rendered 2026-09-08T05:11:50.099378+00:00 from /ceph_data/tahirahmad/GROUND_v2/results_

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
| ground | chair_s=35.53±2.94 | 6 | 500 | chair_i=17.8±1.7; ocr_in=31.7±3.0; ovc_in=154.1±19.7; ocr_held=99.6±0.3 |
| qwen2_5_vl_7b | chair_s=33.36±2.11 | 5 | 500 | chair_i=16.8±0.7; ocr_in=30.9±1.7; ovc_in=156.2±8.3; ocr_held=99.3±0.3 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=77.50±27.31 | 10 | 1000 | f1_adversarial=76.2±26.8; f1_popular=77.7±27.3; f1_random=79.4±28.0; parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=87.58±0.82 | 5 | 1000 | f1_adversarial=86.3±2.8; f1_popular=85.8±1.5; f1_random=87.0±1.4; parse_fail_rate=0.0±0.0 |

## E04

### aokvqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=81.59±1.18 | 8 | 1000 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=88.50±0.28 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=45.16±16.33 | 10 | 1000 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=60.22±1.38 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=47.36±0.99 | 8 | 847 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=52.66±0.00 | 5 | 847 | parse_fail_rate=0.9±0.0 |

### okvqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=60.01±3.64 | 8 | 1000 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=71.65±2.69 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### scienceqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=75.09±26.42 | 10 | 1000 | parse_fail_rate=10.0±31.6 |
| qwen2_5_vl_7b | accuracy=88.16±1.42 | 5 | 1000 | parse_fail_rate=0.1±0.1 |

## E05

### certify
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | ccr=0.00±0.00 | 5 | 200 | — |

## E07

### aokvqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_no_lora | accuracy=87.86±0.34 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_no_lora | chair_s=34.36±2.75 | 5 | 500 | chair_i=16.9±1.0; ocr_in=37.4±1.7; ovc_in=126.7±4.3; ocr_held=99.3±0.5 |
| ground_random | chair_s=35.16±3.28 | 5 | 500 | chair_i=17.3±1.3; ocr_in=37.9±1.9; ovc_in=125.9±6.3; ocr_held=99.2±0.4 |
| ground_shuffled | chair_s=34.48±2.70 | 5 | 500 | chair_i=16.9±1.4; ocr_in=37.4±2.0; ovc_in=125.2±3.0; ocr_held=99.0±0.4 |

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_no_lora | accuracy=61.38±0.77 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_random | accuracy=61.36±0.87 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_shuffled | accuracy=61.32±1.02 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_no_lora | accuracy=52.99±0.82 | 5 | 847 | parse_fail_rate=0.8±0.8 |

### okvqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_no_lora | accuracy=70.66±2.15 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_no_lora | accuracy=88.72±0.75 | 5 | 1000 | f1_adversarial=87.6±2.3; f1_popular=87.1±1.3; f1_random=88.8±1.0; parse_fail_rate=0.0±0.0 |
| ground_random | accuracy=88.60±0.73 | 5 | 1000 | f1_adversarial=87.4±2.5; f1_popular=86.9±1.5; f1_random=88.7±1.2; parse_fail_rate=0.0±0.0 |
| ground_shuffled | accuracy=88.62±0.75 | 5 | 1000 | f1_adversarial=87.5±2.6; f1_popular=86.9±1.4; f1_random=88.7±1.3; parse_fail_rate=0.0±0.0 |

### scienceqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_no_lora | accuracy=88.64±1.19 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_random | accuracy=88.52±1.22 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_shuffled | accuracy=88.60±1.04 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

## R2

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_r2 | chair_s=33.48±2.47 | 5 | 500 | chair_i=16.7±1.3; ocr_in=35.9±2.1; ovc_in=130.2±6.5; ocr_held=99.5±0.2 |
| ground_r2sh | chair_s=33.88±3.58 | 5 | 500 | chair_i=16.9±1.9; ocr_in=37.2±3.2; ovc_in=125.8±8.1; ocr_held=99.5±0.3 |

### certify
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_r2 | ccr=0.00±0.00 | 5 | 200 | — |
| ground_r2sh | ccr=0.00±0.00 | 5 | 200 | — |

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_r2 | accuracy=60.30±1.20 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_r2sh | accuracy=60.40±1.43 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_r2 | accuracy=88.92±0.51 | 5 | 1000 | f1_adversarial=87.8±1.9; f1_popular=87.4±1.2; f1_random=89.0±1.4; parse_fail_rate=0.0±0.0 |
| ground_r2sh | accuracy=89.00±0.45 | 5 | 1000 | f1_adversarial=87.8±1.9; f1_popular=87.6±1.0; f1_random=89.2±1.6; parse_fail_rate=0.0±0.0 |

### scienceqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_r2 | accuracy=88.56±0.95 | 5 | 1000 | parse_fail_rate=0.1±0.1 |
| ground_r2sh | accuracy=88.64±1.13 | 5 | 1000 | parse_fail_rate=0.2±0.1 |

## R3

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_r3 | chair_s=30.80±0.00 | 1 | 500 | chair_i=15.3±0.0; ocr_in=37.8±0.0; ovc_in=128.4±0.0; ocr_held=99.2±0.0 |

### certify
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_r3 | ccr=0.00±0.00 | 1 | 200 | — |

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_r3 | accuracy=59.20±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_r3 | accuracy=89.10±0.00 | 1 | 1000 | f1_adversarial=86.9±0.0; f1_popular=86.3±0.0; f1_random=91.2±0.0; parse_fail_rate=0.0±0.0 |

## R3B

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_r3b | chair_s=33.40±0.00 | 1 | 500 | chair_i=16.1±0.0; ocr_in=36.0±0.0; ovc_in=129.4±0.0; ocr_held=99.0±0.0 |

### certify
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_r3b | ccr=0.00±0.00 | 1 | 200 | — |

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_r3b | accuracy=59.10±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_r3b | accuracy=87.80±0.00 | 1 | 1000 | f1_adversarial=84.1±0.0; f1_popular=85.3±0.0; f1_random=90.2±0.0; parse_fail_rate=0.0±0.0 |

## R3C

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_r3c | chair_s=34.40±0.00 | 1 | 500 | chair_i=16.1±0.0; ocr_in=35.8±0.0; ovc_in=125.0±0.0; ocr_held=98.6±0.0 |

### certify
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_r3c | ccr=0.00±0.00 | 1 | 200 | — |

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_r3c | accuracy=58.80±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_r3c | accuracy=87.70±0.00 | 1 | 1000 | f1_adversarial=84.1±0.0; f1_popular=84.9±0.0; f1_random=90.2±0.0; parse_fail_rate=0.0±0.0 |

## SMOKE

### mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| qwen2_5_vl_7b | accuracy=50.00±0.00 | 1 | 18 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_smoke | accuracy=75.00±0.00 | 1 | 20 | f1_adversarial=66.7±0.0; f1_popular=80.0±0.0; f1_random=50.0±0.0; parse_fail_rate=0.0±0.0 |
