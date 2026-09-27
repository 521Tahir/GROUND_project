# GROUND — Results (generated; do not edit)
_rendered 2026-09-27T03:46:55.447789+00:00 from /ceph_data/tahirahmad/GROUND_v2/results_

## CAL

### calib_aokvqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23 | brier=17.91±1.67 | 5 | 500 | — |
| ground_lar2 | brier=17.99±1.83 | 5 | 500 | — |
| ground_no_lora | brier=18.62±1.60 | 5 | 500 | — |
| qwen2_5_vl_7b | brier=17.91±1.66 | 5 | 500 | — |
| spin | brier=17.91±1.68 | 5 | 500 | — |

### calib_mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23 | brier=59.06±2.00 | 5 | 463 | — |
| ground_lar2 | brier=58.36±2.01 | 5 | 463 | — |
| ground_no_lora | brier=60.28±2.20 | 5 | 463 | — |
| qwen2_5_vl_7b | brier=59.06±2.05 | 5 | 463 | — |
| spin | brier=59.08±2.08 | 5 | 463 | — |

### calib_scienceqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23 | brier=15.95±1.40 | 5 | 500 | — |
| ground_lar2 | brier=15.37±1.28 | 5 | 500 | — |
| ground_no_lora | brier=16.54±1.60 | 5 | 500 | — |
| qwen2_5_vl_7b | brier=15.94±1.41 | 5 | 500 | — |
| spin | brier=15.73±1.41 | 5 | 500 | — |

### conceptf1
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_no_lora | concept_f1=0.03±0.02 | 5 | 200 | — |

## DEV16

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_lar2_ev_base | chair_s=34.00±0.00 | 1 | 200 | chair_i=16.8±0.0; ocr_in=29.5±0.0; ovc_in=155.5±0.0; ocr_held=98.0±0.0 |

## DIAG

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_lar_crd | chair_s=37.50±0.00 | 1 | 200 | chair_i=17.9±0.0; ocr_in=40.5±0.0; ovc_in=126.0±0.0; ocr_held=99.0±0.0 |
| ground_lar_entcrd | chair_s=34.50±0.00 | 1 | 200 | chair_i=16.7±0.0; ocr_in=34.5±0.0; ovc_in=167.5±0.0; ocr_held=99.5±0.0 |
| ground_lar_nocrd | chair_s=34.50±0.00 | 1 | 200 | chair_i=16.7±0.0; ocr_in=34.0±0.0; ovc_in=168.5±0.0; ocr_held=99.5±0.0 |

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

### amber_d
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | action_accuracy=7826.00±393.48 | 5 | 3000 | — |
| internvl2_5_8b | action_accuracy=5914.00±399.91 | 5 | 3000 | — |
| kg_rag | action_accuracy=6378.00±328.82 | 5 | 3000 | — |
| llava_1_5_7b | action_accuracy=8338.00±218.33 | 5 | 3000 | — |
| llava_next_7b | action_accuracy=6604.00±409.06 | 5 | 3000 | — |
| mplug_owl3_7b | action_accuracy=8814.00±339.16 | 5 | 3000 | — |
| mrmkg | action_accuracy=8650.00±215.75 | 5 | 3000 | — |
| opera | action_accuracy=6968.00±257.14 | 5 | 3000 | — |
| posthoc_verifier | action_accuracy=7440.00±332.94 | 5 | 3000 | — |
| qwen2_5_vl_7b | action_accuracy=7440.00±332.94 | 5 | 3000 | — |
| spin | action_accuracy=7494.00±253.83 | 5 | 3000 | — |
| vcd | action_accuracy=7896.00±392.47 | 5 | 3000 | — |

### amber_g
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | generative_task_chair=540.00±29.15 | 5 | 500 | — |
| internvl2_5_8b | generative_task_chair=746.00±24.08 | 5 | 500 | — |
| kg_rag | generative_task_chair=480.00±35.36 | 5 | 500 | — |
| llava_1_5_7b | generative_task_chair=780.00±21.21 | 5 | 500 | — |
| llava_next_7b | generative_task_chair=766.00±26.08 | 5 | 500 | — |
| mplug_owl3_7b | generative_task_chair=700.00±22.36 | 5 | 500 | — |
| mrmkg | generative_task_chair=528.00±64.19 | 5 | 500 | — |
| opera | generative_task_chair=436.00±16.73 | 5 | 500 | — |
| posthoc_verifier | generative_task_chair=506.00±51.28 | 5 | 500 | — |
| qwen2_5_vl_7b | generative_task_chair=510.00±46.37 | 5 | 500 | — |
| spin | generative_task_chair=506.00±8.94 | 5 | 500 | — |
| vcd | generative_task_chair=590.00±30.82 | 5 | 500 | — |

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | chair_s=35.53±2.94 | 6 | 500 | chair_i=17.8±1.7; ocr_in=31.7±3.0; ovc_in=154.1±19.7; ocr_held=99.6±0.3 |
| internvl2_5_8b | chair_s=31.12±2.88 | 5 | 500 | chair_i=15.4±0.5; ocr_in=31.2±1.7; ovc_in=165.4±8.7; ocr_held=99.3±0.5 |
| kg_rag | chair_s=29.32±2.28 | 5 | 500 | chair_i=14.9±1.1; ocr_in=35.5±1.9; ovc_in=135.5±8.3; ocr_held=99.6±0.3 |
| llava_1_5_7b | chair_s=49.08±1.25 | 5 | 500 | chair_i=25.3±0.6; ocr_in=33.4±2.3; ovc_in=129.6±9.2; ocr_held=99.9±0.1 |
| llava_next_7b | chair_s=30.76±0.98 | 5 | 500 | chair_i=16.0±0.9; ocr_in=26.7±1.2; ovc_in=165.9±3.9; ocr_held=99.7±0.3 |
| mplug_owl3_7b | chair_s=24.12±1.32 | 5 | 500 | chair_i=12.9±0.6; ocr_in=42.6±1.2; ovc_in=112.2±3.2; ocr_held=99.6±0.1 |
| mrmkg | chair_s=33.00±1.97 | 5 | 500 | chair_i=16.5±1.0; ocr_in=35.0±2.6; ovc_in=134.5±7.9; ocr_held=99.4±0.5 |
| opera | chair_s=17.60±1.63 | 5 | 500 | chair_i=12.3±1.0; ocr_in=56.2±1.8; ovc_in=100.5±8.7; ocr_held=99.7±0.3 |
| posthoc_verifier | chair_s=28.32±2.44 | 5 | 500 | chair_i=15.2±0.9; ocr_in=92.6±0.5; ovc_in=8.0±0.8; ocr_held=99.4±0.3 |
| qwen2_5_vl_7b | chair_s=33.36±2.11 | 5 | 500 | chair_i=16.8±0.7; ocr_in=30.9±1.7; ovc_in=156.2±8.3; ocr_held=99.3±0.3 |
| spin | chair_s=23.64±1.66 | 5 | 500 | chair_i=14.7±0.3; ocr_in=47.2±1.6; ovc_in=113.7±9.8; ocr_held=99.4±0.4 |
| vcd | chair_s=37.64±2.12 | 5 | 500 | chair_i=18.5±0.7; ocr_in=29.7±3.6; ovc_in=153.8±10.2; ocr_held=99.4±0.4 |

### mmhal
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_no_lora | hallucination_rate=23.33±3.26 | 5 | 96 | — |
| internvl2_5_8b | hallucination_rate=33.33±0.00 | 5 | 96 | — |
| kg_rag | hallucination_rate=26.04±0.00 | 5 | 96 | — |
| llava_1_5_7b | hallucination_rate=53.12±0.00 | 5 | 96 | — |
| llava_next_7b | hallucination_rate=36.46±0.00 | 5 | 96 | — |
| mplug_owl3_7b | hallucination_rate=69.79±0.00 | 5 | 96 | — |
| mrmkg | hallucination_rate=46.88±11.15 | 5 | 96 | — |
| opera | hallucination_rate=37.50±0.00 | 5 | 96 | — |
| posthoc_verifier | hallucination_rate=26.04±2.33 | 5 | 96 | — |
| qwen2_5_vl_7b | hallucination_rate=30.21±0.00 | 5 | 96 | — |
| spin | hallucination_rate=39.58±0.00 | 5 | 96 | — |
| vcd | hallucination_rate=29.79±3.34 | 5 | 96 | — |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=77.50±27.31 | 10 | 1000 | f1_adversarial=76.2±26.8; f1_popular=77.7±27.3; f1_random=79.4±28.0; parse_fail_rate=0.0±0.0 |
| internvl2_5_8b | accuracy=90.28±0.97 | 4 | 1000 | f1_adversarial=87.6±2.1; f1_popular=90.4±0.4; f1_random=93.6±1.5; parse_fail_rate=0.0±0.0 |
| kg_rag | accuracy=87.42±0.90 | 5 | 1000 | f1_adversarial=85.6±1.3; f1_popular=85.4±1.3; f1_random=90.0±2.0; parse_fail_rate=0.0±0.0 |
| llava_1_5_7b | accuracy=85.62±1.73 | 4 | 1000 | f1_adversarial=82.9±4.3; f1_popular=85.0±1.3; f1_random=85.2±1.9; parse_fail_rate=0.0±0.0 |
| llava_next_7b | accuracy=88.50±0.55 | 4 | 1000 | f1_adversarial=87.7±1.1; f1_popular=87.1±1.1; f1_random=87.7±1.7; parse_fail_rate=0.0±0.0 |
| mplug_owl3_7b | accuracy=87.84±0.94 | 5 | 1000 | f1_adversarial=86.8±3.2; f1_popular=86.6±1.2; f1_random=86.9±1.9; parse_fail_rate=0.0±0.0 |
| mrmkg | accuracy=88.40±0.82 | 5 | 1000 | f1_adversarial=86.8±2.5; f1_popular=87.1±1.3; f1_random=88.8±0.8; parse_fail_rate=0.0±0.0 |
| opera | accuracy=87.96±0.77 | 5 | 1000 | f1_adversarial=86.9±2.4; f1_popular=86.0±1.7; f1_random=87.7±1.4; parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=87.58±0.82 | 5 | 1000 | f1_adversarial=86.3±2.8; f1_popular=85.8±1.5; f1_random=87.0±1.4; parse_fail_rate=0.0±0.0 |
| spin | accuracy=87.54±0.82 | 5 | 1000 | f1_adversarial=86.4±2.7; f1_popular=85.7±1.5; f1_random=86.9±1.5; parse_fail_rate=0.0±0.0 |

## E04

### aokvqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=81.59±1.18 | 8 | 1000 | parse_fail_rate=0.0±0.0 |
| internvl2_5_8b | accuracy=87.20±0.37 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| kg_rag | accuracy=82.82±0.44 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| llava_1_5_7b | accuracy=79.76±0.54 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| llava_next_7b | accuracy=82.82±0.28 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| mplug_owl3_7b | accuracy=88.68±0.33 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| mrmkg | accuracy=88.34±0.43 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| opera | accuracy=83.60±0.45 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| posthoc_verifier | accuracy=88.50±0.28 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=88.50±0.28 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| spin | accuracy=88.52±0.31 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| vcd | accuracy=86.58±0.41 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=45.16±16.33 | 10 | 1000 | parse_fail_rate=0.0±0.0 |
| internvl2_5_8b | accuracy=61.98±0.46 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| kg_rag | accuracy=50.78±1.07 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| llava_1_5_7b | accuracy=59.02±0.86 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| llava_next_7b | accuracy=63.34±0.86 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| mplug_owl3_7b | accuracy=63.64±0.66 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| mrmkg | accuracy=63.54±0.62 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| opera | accuracy=59.68±1.50 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| posthoc_verifier | accuracy=60.22±1.38 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=60.22±1.38 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| spin | accuracy=58.84±1.02 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| vcd | accuracy=58.42±0.80 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=47.36±0.99 | 8 | 847 | parse_fail_rate=0.0±0.0 |
| internvl2_5_8b | accuracy=56.43±0.00 | 5 | 847 | parse_fail_rate=0.0±0.0 |
| kg_rag | accuracy=46.28±0.00 | 5 | 847 | parse_fail_rate=3.2±0.0 |
| llava_1_5_7b | accuracy=36.13±0.00 | 5 | 847 | parse_fail_rate=0.0±0.0 |
| llava_next_7b | accuracy=37.90±0.00 | 5 | 847 | parse_fail_rate=0.0±0.0 |
| mplug_owl3_7b | accuracy=50.06±0.00 | 5 | 847 | parse_fail_rate=0.0±0.0 |
| mrmkg | accuracy=54.17±0.23 | 5 | 847 | parse_fail_rate=0.0±0.0 |
| opera | accuracy=49.94±0.00 | 5 | 847 | parse_fail_rate=0.0±0.0 |
| posthoc_verifier | accuracy=52.66±0.00 | 5 | 847 | parse_fail_rate=0.9±0.0 |
| qwen2_5_vl_7b | accuracy=52.66±0.00 | 5 | 847 | parse_fail_rate=0.9±0.0 |
| spin | accuracy=52.66±0.00 | 5 | 847 | parse_fail_rate=0.8±0.0 |
| vcd | accuracy=49.82±1.71 | 5 | 847 | parse_fail_rate=0.7±0.4 |

### muslr
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=59.02±1.20 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| internvl2_5_8b | accuracy=58.78±0.24 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| kg_rag | accuracy=62.72±0.29 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| llava_1_5_7b | accuracy=59.40±0.26 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| llava_next_7b | accuracy=58.12±0.41 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| mplug_owl3_7b | accuracy=62.38±0.38 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| mrmkg | accuracy=65.92±2.99 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| opera | accuracy=55.46±0.48 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| posthoc_verifier | accuracy=58.88±0.40 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=58.88±0.40 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| spin | accuracy=59.02±0.38 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| vcd | accuracy=53.92±2.97 | 5 | 1000 | parse_fail_rate=0.1±0.0 |

### okvqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=60.01±3.64 | 8 | 1000 | parse_fail_rate=0.0±0.0 |
| internvl2_5_8b | accuracy=77.08±0.71 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| kg_rag | accuracy=48.54±1.72 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| llava_1_5_7b | accuracy=64.09±0.76 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| llava_next_7b | accuracy=68.00±0.64 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| mplug_owl3_7b | accuracy=78.52±1.66 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| mrmkg | accuracy=75.33±2.03 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| opera | accuracy=61.47±2.29 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| posthoc_verifier | accuracy=71.65±2.69 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=71.65±2.69 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| spin | accuracy=61.81±3.10 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| vcd | accuracy=64.74±2.55 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| posthoc_verifier | accuracy=87.58±0.82 | 5 | 1000 | f1_adversarial=86.3±2.8; f1_popular=85.8±1.5; f1_random=87.0±1.4; parse_fail_rate=0.0±0.0 |
| vcd | accuracy=88.46±1.56 | 5 | 1000 | f1_adversarial=87.6±2.7; f1_popular=86.7±3.0; f1_random=87.9±2.3; parse_fail_rate=0.0±0.0 |

### scienceqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | accuracy=75.09±26.42 | 10 | 1000 | parse_fail_rate=10.0±31.6 |
| internvl2_5_8b | accuracy=98.20±0.25 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| kg_rag | accuracy=85.92±1.58 | 5 | 1000 | parse_fail_rate=0.3±0.1 |
| llava_1_5_7b | accuracy=65.12±1.51 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| llava_next_7b | accuracy=72.02±1.03 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| mplug_owl3_7b | accuracy=95.46±0.36 | 5 | 1000 | parse_fail_rate=0.0±0.1 |
| mrmkg | accuracy=93.68±0.72 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| opera | accuracy=84.32±1.74 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| posthoc_verifier | accuracy=88.16±1.42 | 5 | 1000 | parse_fail_rate=0.1±0.1 |
| qwen2_5_vl_7b | accuracy=88.16±1.42 | 5 | 1000 | parse_fail_rate=0.1±0.1 |
| spin | accuracy=88.14±1.37 | 5 | 1000 | parse_fail_rate=0.0±0.1 |
| vcd | accuracy=86.64±1.22 | 5 | 1000 | parse_fail_rate=0.2±0.1 |

## E05

### certify
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground | ccr=0.00±0.00 | 5 | 200 | — |

## E06

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_llava | chair_s=52.96±2.29 | 5 | 500 | chair_i=27.8±0.5; ocr_in=40.8±5.1; ovc_in=110.0±12.9; ocr_held=99.8±0.2 |
| ground_llava_gx23 | chair_s=48.92±0.87 | 5 | 500 | chair_i=25.6±0.3; ocr_in=33.6±1.4; ovc_in=127.8±8.4; ocr_held=99.9±0.2 |

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_llava | accuracy=0.50±0.60 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_llava_gx23 | accuracy=58.52±1.19 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_llava | accuracy=36.43±0.49 | 5 | 847 | parse_fail_rate=0.0±0.0 |
| ground_llava_gx23 | accuracy=35.85±0.72 | 5 | 794 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_llava | accuracy=84.60±1.49 | 5 | 1000 | f1_adversarial=80.4±4.2; f1_popular=83.5±1.6; f1_random=84.1±2.5; parse_fail_rate=0.0±0.0 |
| ground_llava_gx23 | accuracy=86.08±0.80 | 5 | 1000 | f1_adversarial=82.7±3.7; f1_popular=85.3±1.1; f1_random=90.7±2.0; parse_fail_rate=0.0±0.0 |

## E07

### amber_d
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23_random | action_accuracy=7462.00±349.81 | 5 | 3000 | — |
| ground_gx23_shuffled | action_accuracy=7394.00±321.76 | 5 | 3000 | — |

### aokvqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_no_lora | accuracy=87.86±0.34 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23_shuffled | chair_s=33.28±2.25 | 5 | 500 | chair_i=16.7±0.8; ocr_in=32.0±2.1; ovc_in=150.2±7.2; ocr_held=99.1±0.7 |
| ground_no_agca | chair_s=33.92±1.82 | 5 | 500 | chair_i=16.9±1.1; ocr_in=38.0±3.2; ovc_in=121.8±9.7; ocr_held=99.5±0.5 |
| ground_no_crd | chair_s=34.08±1.35 | 5 | 500 | chair_i=17.0±0.4; ocr_in=31.5±2.0; ovc_in=156.8±8.0; ocr_held=99.3±0.5 |
| ground_no_lora | chair_s=34.36±2.75 | 5 | 500 | chair_i=16.9±1.0; ocr_in=37.4±1.7; ovc_in=126.7±4.3; ocr_held=99.3±0.5 |
| ground_no_omp | chair_s=34.88±1.04 | 5 | 500 | chair_i=17.3±0.9; ocr_in=30.9±1.7; ovc_in=157.4±10.6; ocr_held=99.3±0.4 |
| ground_random | chair_s=35.16±3.28 | 5 | 500 | chair_i=17.3±1.3; ocr_in=37.9±1.9; ovc_in=125.9±6.3; ocr_held=99.2±0.4 |
| ground_shuffled | chair_s=34.48±2.70 | 5 | 500 | chair_i=16.9±1.4; ocr_in=37.4±2.0; ovc_in=125.2±3.0; ocr_held=99.0±0.4 |

### certify
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23_random | ccr=0.00±0.00 | 5 | 200 | — |
| ground_gx23_shuffled | ccr=0.00±0.00 | 5 | 200 | — |

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23_shuffled | accuracy=60.18±1.25 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_no_agca | accuracy=61.10±0.91 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_no_crd | accuracy=60.96±0.72 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_no_lora | accuracy=61.38±0.77 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_no_omp | accuracy=60.12±1.20 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_random | accuracy=61.36±0.87 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_shuffled | accuracy=61.32±1.02 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### mmhal
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23_random | hallucination_rate=25.21±2.98 | 5 | 96 | — |
| ground_gx23_shuffled | hallucination_rate=27.92±3.41 | 5 | 96 | — |

### mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23_shuffled | accuracy=52.73±0.24 | 5 | 847 | parse_fail_rate=1.0±0.1 |
| ground_no_lora | accuracy=52.99±0.82 | 5 | 847 | parse_fail_rate=0.8±0.8 |

### okvqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_no_lora | accuracy=70.66±2.15 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23_random | accuracy=89.12±0.55 | 5 | 1000 | f1_adversarial=87.7±2.3; f1_popular=88.2±1.1; f1_random=89.4±1.7; parse_fail_rate=0.0±0.0 |
| ground_gx23_shuffled | accuracy=87.54±1.14 | 5 | 1000 | f1_adversarial=86.1±3.3; f1_popular=85.9±1.8; f1_random=87.0±1.0; parse_fail_rate=0.0±0.0 |
| ground_no_agca | accuracy=89.06±0.58 | 5 | 1000 | f1_adversarial=88.1±2.0; f1_popular=87.6±1.2; f1_random=89.0±1.9; parse_fail_rate=0.0±0.0 |
| ground_no_crd | accuracy=88.98±0.72 | 5 | 1000 | f1_adversarial=87.8±2.6; f1_popular=87.8±1.4; f1_random=88.9±1.6; parse_fail_rate=0.0±0.0 |
| ground_no_lora | accuracy=88.72±0.75 | 5 | 1000 | f1_adversarial=87.6±2.3; f1_popular=87.1±1.3; f1_random=88.8±1.0; parse_fail_rate=0.0±0.0 |
| ground_no_omp | accuracy=87.54±1.00 | 5 | 1000 | f1_adversarial=86.2±3.1; f1_popular=85.9±1.8; f1_random=86.9±1.3; parse_fail_rate=0.0±0.0 |
| ground_random | accuracy=88.60±0.73 | 5 | 1000 | f1_adversarial=87.4±2.5; f1_popular=86.9±1.5; f1_random=88.7±1.2; parse_fail_rate=0.0±0.0 |
| ground_shuffled | accuracy=88.62±0.75 | 5 | 1000 | f1_adversarial=87.5±2.6; f1_popular=86.9±1.4; f1_random=88.7±1.3; parse_fail_rate=0.0±0.0 |

### scienceqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_no_agca | accuracy=88.24±1.38 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_no_crd | accuracy=90.64±1.00 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_no_lora | accuracy=88.64±1.19 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_no_omp | accuracy=89.50±1.09 | 5 | 1000 | parse_fail_rate=0.1±0.1 |
| ground_random | accuracy=88.52±1.22 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_shuffled | accuracy=88.60±1.04 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

## E08

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_e08_box_only | chair_s=34.40±0.00 | 1 | 500 | chair_i=16.9±0.0; ocr_in=59.6±0.0; ovc_in=62.4±0.0; ocr_held=99.2±0.0 |
| ground_e08_cone_only | chair_s=36.20±0.00 | 1 | 500 | chair_i=19.0±0.0; ocr_in=75.2±0.0; ovc_in=34.4±0.0; ocr_held=99.8±0.0 |
| ground_e08_fixed_curvature | chair_s=31.00±0.00 | 1 | 500 | chair_i=15.1±0.0; ocr_in=41.2±0.0; ovc_in=119.2±0.0; ocr_held=99.0±0.0 |
| ground_e08_single_space | chair_s=35.20±0.00 | 1 | 500 | chair_i=17.6±0.0; ocr_in=38.4±0.0; ovc_in=123.0±0.0; ocr_held=98.6±0.0 |
| ground_e08v23_fixed_curvature | chair_s=34.40±0.00 | 1 | 500 | chair_i=17.4±0.0; ocr_in=43.2±0.0; ovc_in=112.0±0.0; ocr_held=99.6±0.0 |
| ground_e08v23_single_space | chair_s=34.60±0.00 | 1 | 500 | chair_i=17.2±0.0; ocr_in=43.2±0.0; ovc_in=111.6±0.0; ocr_held=99.4±0.0 |

### certify
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_e08v23_fixed_curvature | ccr=0.00±0.00 | 1 | 200 | — |
| ground_e08v23_single_space | ccr=0.00±0.00 | 1 | 200 | — |

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_e08_box_only | accuracy=60.00±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e08_cone_only | accuracy=58.50±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e08_fixed_curvature | accuracy=60.20±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e08_single_space | accuracy=60.50±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e08v23_fixed_curvature | accuracy=57.70±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e08v23_single_space | accuracy=57.90±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |

### mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_e08v23_fixed_curvature | accuracy=52.89±0.00 | 1 | 847 | parse_fail_rate=0.9±0.0 |
| ground_e08v23_single_space | accuracy=52.77±0.00 | 1 | 847 | parse_fail_rate=1.1±0.0 |

### muslr
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_e08_box_only | accuracy=60.10±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e08_cone_only | accuracy=59.30±0.00 | 1 | 1000 | parse_fail_rate=0.1±0.0 |
| ground_e08_fixed_curvature | accuracy=60.30±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e08_single_space | accuracy=60.70±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e08v23_fixed_curvature | accuracy=59.20±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e08v23_single_space | accuracy=59.20±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_e08_box_only | accuracy=88.90±0.00 | 1 | 1000 | f1_adversarial=86.5±0.0; f1_popular=86.1±0.0; f1_random=91.2±0.0; parse_fail_rate=0.0±0.0 |
| ground_e08_cone_only | accuracy=88.40±0.00 | 1 | 1000 | f1_adversarial=85.7±0.0; f1_popular=85.7±0.0; f1_random=90.6±0.0; parse_fail_rate=0.0±0.0 |
| ground_e08_fixed_curvature | accuracy=88.70±0.00 | 1 | 1000 | f1_adversarial=86.1±0.0; f1_popular=86.1±0.0; f1_random=90.9±0.0; parse_fail_rate=0.0±0.0 |
| ground_e08_single_space | accuracy=88.80±0.00 | 1 | 1000 | f1_adversarial=86.1±0.0; f1_popular=86.1±0.0; f1_random=91.2±0.0; parse_fail_rate=0.0±0.0 |
| ground_e08v23_fixed_curvature | accuracy=89.00±0.00 | 1 | 1000 | f1_adversarial=85.9±0.0; f1_popular=87.0±0.0; f1_random=91.6±0.0; parse_fail_rate=0.0±0.0 |
| ground_e08v23_single_space | accuracy=88.90±0.00 | 1 | 1000 | f1_adversarial=85.6±0.0; f1_popular=87.0±0.0; f1_random=91.6±0.0; parse_fail_rate=0.0±0.0 |

## E09

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_e09_cor10 | chair_s=32.40±0.00 | 1 | 500 | chair_i=16.2±0.0; ocr_in=38.8±0.0; ovc_in=121.0±0.0; ocr_held=99.2±0.0 |
| ground_e09_cor20 | chair_s=34.60±0.00 | 1 | 500 | chair_i=16.3±0.0; ocr_in=36.8±0.0; ovc_in=140.4±0.0; ocr_held=99.0±0.0 |
| ground_e09_cov25 | chair_s=32.80±0.00 | 1 | 500 | chair_i=16.5±0.0; ocr_in=32.6±0.0; ovc_in=150.2±0.0; ocr_held=99.4±0.0 |
| ground_e09_cov50 | chair_s=34.20±0.00 | 1 | 500 | chair_i=16.9±0.0; ocr_in=31.6±0.0; ovc_in=156.0±0.0; ocr_held=98.8±0.0 |
| ground_e09_cov75 | chair_s=34.40±0.00 | 1 | 500 | chair_i=16.9±0.0; ocr_in=35.0±0.0; ovc_in=135.8±0.0; ocr_held=99.2±0.0 |
| ground_e09v23_cor10 | chair_s=32.80±0.00 | 1 | 500 | chair_i=17.2±0.0; ocr_in=44.4±0.0; ovc_in=104.6±0.0; ocr_held=98.6±0.0 |
| ground_e09v23_cor20 | chair_s=31.20±0.00 | 1 | 500 | chair_i=18.4±0.0; ocr_in=46.2±0.0; ovc_in=106.2±0.0; ocr_held=97.8±0.0 |
| ground_e09v23_cov25 | chair_s=31.40±0.00 | 1 | 500 | chair_i=15.7±0.0; ocr_in=33.8±0.0; ovc_in=154.8±0.0; ocr_held=99.4±0.0 |
| ground_e09v23_cov50 | chair_s=31.60±0.00 | 1 | 500 | chair_i=15.3±0.0; ocr_in=32.2±0.0; ovc_in=148.0±0.0; ocr_held=98.6±0.0 |
| ground_e09v23_cov75 | chair_s=32.80±0.00 | 1 | 500 | chair_i=16.6±0.0; ocr_in=39.6±0.0; ovc_in=133.2±0.0; ocr_held=99.2±0.0 |

### certify
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_e09v23_cor10 | ccr=0.00±0.00 | 1 | 200 | — |
| ground_e09v23_cor20 | ccr=0.00±0.00 | 1 | 200 | — |
| ground_e09v23_cov25 | ccr=0.00±0.00 | 1 | 200 | — |
| ground_e09v23_cov50 | ccr=0.00±0.00 | 1 | 200 | — |
| ground_e09v23_cov75 | ccr=0.00±0.00 | 1 | 200 | — |

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_e09_cor10 | accuracy=60.70±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e09_cor20 | accuracy=60.50±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e09_cov25 | accuracy=60.30±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e09_cov50 | accuracy=60.80±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e09_cov75 | accuracy=60.50±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e09v23_cor10 | accuracy=57.70±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e09v23_cor20 | accuracy=57.70±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e09v23_cov25 | accuracy=57.90±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e09v23_cov50 | accuracy=57.60±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e09v23_cov75 | accuracy=57.90±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |

### mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_e09_cor10 | accuracy=53.25±0.00 | 1 | 847 | parse_fail_rate=1.1±0.0 |
| ground_e09_cor20 | accuracy=52.54±0.00 | 1 | 847 | parse_fail_rate=0.9±0.0 |
| ground_e09_cov25 | accuracy=52.42±0.00 | 1 | 847 | parse_fail_rate=0.9±0.0 |
| ground_e09_cov50 | accuracy=53.13±0.00 | 1 | 847 | parse_fail_rate=0.9±0.0 |
| ground_e09_cov75 | accuracy=52.30±0.00 | 1 | 847 | parse_fail_rate=0.9±0.0 |
| ground_e09v23_cor10 | accuracy=53.01±0.00 | 1 | 847 | parse_fail_rate=0.9±0.0 |
| ground_e09v23_cor20 | accuracy=52.66±0.00 | 1 | 847 | parse_fail_rate=0.9±0.0 |
| ground_e09v23_cov25 | accuracy=52.66±0.00 | 1 | 847 | parse_fail_rate=1.1±0.0 |
| ground_e09v23_cov50 | accuracy=52.77±0.00 | 1 | 847 | parse_fail_rate=0.9±0.0 |
| ground_e09v23_cov75 | accuracy=53.01±0.00 | 1 | 847 | parse_fail_rate=0.9±0.0 |

### muslr
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_e09v23_cor10 | accuracy=58.90±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e09v23_cor20 | accuracy=59.10±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e09v23_cov25 | accuracy=58.90±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e09v23_cov50 | accuracy=59.10±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_e09v23_cov75 | accuracy=58.90±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_e09_cor10 | accuracy=89.00±0.00 | 1 | 1000 | f1_adversarial=86.5±0.0; f1_popular=86.4±0.0; f1_random=91.2±0.0; parse_fail_rate=0.0±0.0 |
| ground_e09_cor20 | accuracy=88.80±0.00 | 1 | 1000 | f1_adversarial=86.5±0.0; f1_popular=86.1±0.0; f1_random=90.9±0.0; parse_fail_rate=0.0±0.0 |
| ground_e09_cov25 | accuracy=88.60±0.00 | 1 | 1000 | f1_adversarial=86.5±0.0; f1_popular=85.4±0.0; f1_random=90.9±0.0; parse_fail_rate=0.0±0.0 |
| ground_e09_cov50 | accuracy=89.20±0.00 | 1 | 1000 | f1_adversarial=87.3±0.0; f1_popular=86.1±0.0; f1_random=91.6±0.0; parse_fail_rate=0.0±0.0 |
| ground_e09_cov75 | accuracy=89.10±0.00 | 1 | 1000 | f1_adversarial=87.3±0.0; f1_popular=86.1±0.0; f1_random=91.2±0.0; parse_fail_rate=0.0±0.0 |
| ground_e09v23_cor10 | accuracy=88.30±0.00 | 1 | 1000 | f1_adversarial=86.0±0.0; f1_popular=85.5±0.0; f1_random=90.6±0.0; parse_fail_rate=0.0±0.0 |
| ground_e09v23_cor20 | accuracy=88.10±0.00 | 1 | 1000 | f1_adversarial=85.8±0.0; f1_popular=86.6±0.0; f1_random=88.8±0.0; parse_fail_rate=0.0±0.0 |
| ground_e09v23_cov25 | accuracy=87.00±0.00 | 1 | 1000 | f1_adversarial=82.9±0.0; f1_popular=85.3±0.0; f1_random=88.5±0.0; parse_fail_rate=0.0±0.0 |
| ground_e09v23_cov50 | accuracy=86.50±0.00 | 1 | 1000 | f1_adversarial=81.4±0.0; f1_popular=84.2±0.0; f1_random=89.2±0.0; parse_fail_rate=0.0±0.0 |
| ground_e09v23_cov75 | accuracy=88.20±0.00 | 1 | 1000 | f1_adversarial=85.1±0.0; f1_popular=85.9±0.0; f1_random=90.6±0.0; parse_fail_rate=0.0±0.0 |

## E10

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_b01.0 | chair_s=33.50±0.00 | 1 | 200 | chair_i=15.8±0.0; ocr_in=34.5±0.0; ovc_in=132.0±0.0; ocr_held=99.5±0.0 |
| ground_b02.0 | chair_s=33.00±0.00 | 1 | 200 | chair_i=15.8±0.0; ocr_in=36.5±0.0; ovc_in=130.5±0.0; ocr_held=99.0±0.0 |
| ground_b04.0 | chair_s=35.00±0.00 | 1 | 200 | chair_i=17.3±0.0; ocr_in=38.0±0.0; ovc_in=127.5±0.0; ocr_held=99.0±0.0 |
| ground_b08.0 | chair_s=33.50±0.00 | 1 | 200 | chair_i=16.1±0.0; ocr_in=37.5±0.0; ovc_in=126.0±0.0; ocr_held=99.0±0.0 |
| ground_gx23_b01.0_dev | chair_s=32.83±2.02 | 3 | 200 | chair_i=16.8±0.1; ocr_in=40.7±0.8; ovc_in=108.2±1.3; ocr_held=98.3±0.3 |
| ground_gx23_b02.0_dev | chair_s=33.67±1.76 | 3 | 200 | chair_i=17.3±0.1; ocr_in=41.3±0.6; ovc_in=106.3±2.0; ocr_held=98.5±0.5 |
| ground_gx23_b04.0_dev | chair_s=33.33±2.84 | 3 | 200 | chair_i=17.2±0.3; ocr_in=40.8±0.8; ovc_in=106.3±2.8; ocr_held=98.7±0.6 |
| ground_gx23_b08.0_dev | chair_s=33.00±2.78 | 3 | 200 | chair_i=17.0±0.3; ocr_in=40.8±0.8; ovc_in=106.2±2.9; ocr_held=98.7±0.3 |

### gqa_dev
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23_k1 | accuracy=76.33±1.10 | 3 | 500 | parse_fail_rate=0.0±0.0 |
| ground_gx23_k16 | accuracy=76.00±1.44 | 3 | 500 | parse_fail_rate=0.0±0.0 |
| ground_gx23_k32 | accuracy=76.07±1.17 | 3 | 500 | parse_fail_rate=0.0±0.0 |
| ground_gx23_k4 | accuracy=76.13±1.45 | 3 | 500 | parse_fail_rate=0.0±0.0 |
| ground_gx23_k8 | accuracy=76.13±1.45 | 3 | 500 | parse_fail_rate=0.0±0.0 |
| ground_gx23_lam0.0 | accuracy=76.07±1.17 | 3 | 500 | parse_fail_rate=0.0±0.0 |
| ground_gx23_lam0.25 | accuracy=76.07±0.99 | 3 | 500 | parse_fail_rate=0.0±0.0 |
| ground_gx23_lam0.5 | accuracy=76.13±1.45 | 3 | 500 | parse_fail_rate=0.0±0.0 |
| ground_gx23_lam1.0 | accuracy=76.07±1.33 | 3 | 500 | parse_fail_rate=0.0±0.0 |
| ground_gx23_lam2.0 | accuracy=76.13±1.10 | 3 | 500 | parse_fail_rate=0.0±0.0 |
| ground_k16 | accuracy=78.20±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |
| ground_k32 | accuracy=78.40±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |
| ground_k4 | accuracy=78.40±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |
| ground_k8 | accuracy=78.00±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |
| ground_lam0.0 | accuracy=78.00±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |
| ground_lam0.25 | accuracy=78.00±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |
| ground_lam0.5 | accuracy=78.00±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |
| ground_lam1.0 | accuracy=78.00±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |
| ground_lam2.0 | accuracy=78.00±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |

## E11

### cost
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23 | added_params=3063434400.00±0.00 | 1 | 20 | — |
| ground_gx23_fastpath | added_params=3063434400.00±0.00 | 1 | 20 | — |
| ground_gx23_fastpath2_r1 | added_params=3063434400.00±0.00 | 1 | 20 | — |
| ground_gx23_fastpath2_r2 | added_params=3063434400.00±0.00 | 1 | 20 | — |
| ground_gx23_fastpath2_r3 | added_params=3063434400.00±0.00 | 1 | 20 | — |
| ground_gx23_fastpath_r2 | added_params=3063434400.00±0.00 | 1 | 20 | — |
| ground_gx23_fastpath_r3 | added_params=3063434400.00±0.00 | 1 | 20 | — |
| ground_gx23_nocrd | added_params=3063434400.00±0.00 | 1 | 20 | — |
| ground_gx23_nocrd_noomp | added_params=3063434400.00±0.00 | 1 | 20 | — |
| ground_gx23_noscrd | added_params=3063434400.00±0.00 | 1 | 20 | — |
| ground_gx23_noscrd_noagca | added_params=3063434400.00±0.00 | 1 | 20 | — |
| ground_no_lora_r1 | added_params=853341507400.00±0.00 | 1 | 20 | — |
| ground_no_lora_r2 | added_params=853341507400.00±0.00 | 1 | 20 | — |
| ground_no_lora_r3 | added_params=853341507400.00±0.00 | 1 | 20 | — |
| opera_r1 | added_params=0.00±0.00 | 1 | 20 | — |
| opera_r2 | added_params=0.00±0.00 | 1 | 20 | — |
| opera_r3 | added_params=0.00±0.00 | 1 | 20 | — |
| posthoc_verifier_r1 | added_params=0.00±0.00 | 1 | 20 | — |
| posthoc_verifier_r2 | added_params=0.00±0.00 | 1 | 20 | — |
| posthoc_verifier_r3 | added_params=0.00±0.00 | 1 | 20 | — |
| qwen2_5_vl_7b_r1 | added_params=0.00±0.00 | 1 | 20 | — |
| qwen2_5_vl_7b_r2 | added_params=0.00±0.00 | 1 | 20 | — |
| qwen2_5_vl_7b_r3 | added_params=0.00±0.00 | 1 | 20 | — |
| spin_r1 | added_params=0.00±0.00 | 1 | 20 | — |
| spin_r2 | added_params=0.00±0.00 | 1 | 20 | — |
| spin_r3 | added_params=0.00±0.00 | 1 | 20 | — |
| vcd_r1 | added_params=0.00±0.00 | 1 | 20 | — |
| vcd_r2 | added_params=0.00±0.00 | 1 | 20 | — |
| vcd_r3 | added_params=0.00±0.00 | 1 | 20 | — |

## E12

### scaling
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| agca_bench | None=0.00±0.00 | 0 | 12 | — |

## E13

### amber_d
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_tl | action_accuracy=7614.00±145.19 | 5 | 3000 | — |

### aokvqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_tl | accuracy=87.56±0.45 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_tl | chair_s=35.16±1.55 | 5 | 500 | chair_i=17.6±0.4; ocr_in=38.2±2.7; ovc_in=120.9±9.0; ocr_held=99.6±0.5 |

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_tl | accuracy=63.52±0.75 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### mmhal
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_tl | hallucination_rate=26.25±0.87 | 5 | 96 | — |

### mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_tl | accuracy=54.45±0.42 | 5 | 847 | parse_fail_rate=0.1±0.2 |

### muslr
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_tl | accuracy=66.64±2.19 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### okvqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_tl | accuracy=75.13±1.31 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_tl | accuracy=88.06±0.51 | 5 | 1000 | f1_adversarial=85.8±2.2; f1_popular=87.6±1.3; f1_random=88.2±1.2; parse_fail_rate=0.0±0.0 |

### scienceqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_tl | accuracy=93.60±0.94 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

## E14

### amber_d
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_caoc | action_accuracy=7510.00±0.00 | 1 | 3000 | — |
| ground_soc_e1 | action_accuracy=7510.00±0.00 | 1 | 3000 | — |
| ground_soc_m1 | action_accuracy=7570.00±0.00 | 1 | 3000 | — |
| ground_soc_m2 | action_accuracy=7630.00±0.00 | 1 | 3000 | — |
| ground_vgc_k1 | action_accuracy=7460.00±0.00 | 1 | 3000 | — |
| ground_vgc_k2 | action_accuracy=7510.00±0.00 | 1 | 3000 | — |

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_caoc | accuracy=62.90±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_soc_e1 | accuracy=63.10±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_soc_m1 | accuracy=62.90±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_soc_m2 | accuracy=63.40±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_vgc_k1 | accuracy=63.20±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_vgc_k2 | accuracy=62.60±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |

### mmhal
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_caoc | hallucination_rate=21.88±0.00 | 1 | 96 | — |
| ground_soc_e1 | hallucination_rate=29.17±0.00 | 1 | 96 | — |
| ground_soc_m1 | hallucination_rate=26.04±0.00 | 1 | 96 | — |
| ground_soc_m2 | hallucination_rate=27.08±0.00 | 1 | 96 | — |
| ground_vgc_k1 | hallucination_rate=27.08±0.00 | 1 | 96 | — |
| ground_vgc_k2 | hallucination_rate=26.04±0.00 | 1 | 96 | — |

### mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_caoc | accuracy=53.13±0.00 | 1 | 847 | parse_fail_rate=0.1±0.0 |
| ground_soc_e1 | accuracy=52.89±0.00 | 1 | 847 | parse_fail_rate=0.1±0.0 |
| ground_soc_m1 | accuracy=53.36±0.00 | 1 | 847 | parse_fail_rate=0.1±0.0 |
| ground_soc_m2 | accuracy=53.25±0.00 | 1 | 847 | parse_fail_rate=0.1±0.0 |
| ground_vgc_k1 | accuracy=53.25±0.00 | 1 | 847 | parse_fail_rate=0.0±0.0 |
| ground_vgc_k2 | accuracy=53.01±0.00 | 1 | 847 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_caoc | accuracy=87.10±0.00 | 1 | 1000 | f1_adversarial=82.0±0.0; f1_popular=85.8±0.0; f1_random=89.6±0.0; parse_fail_rate=0.0±0.0 |
| ground_soc_e1 | accuracy=87.30±0.00 | 1 | 1000 | f1_adversarial=81.7±0.0; f1_popular=86.5±0.0; f1_random=89.9±0.0; parse_fail_rate=0.0±0.0 |
| ground_soc_m1 | accuracy=87.10±0.00 | 1 | 1000 | f1_adversarial=82.1±0.0; f1_popular=86.2±0.0; f1_random=89.2±0.0; parse_fail_rate=0.0±0.0 |
| ground_soc_m2 | accuracy=87.20±0.00 | 1 | 1000 | f1_adversarial=82.5±0.0; f1_popular=86.2±0.0; f1_random=89.2±0.0; parse_fail_rate=0.0±0.0 |
| ground_vgc_k1 | accuracy=87.20±0.00 | 1 | 1000 | f1_adversarial=82.8±0.0; f1_popular=86.2±0.0; f1_random=88.9±0.0; parse_fail_rate=0.0±0.0 |
| ground_vgc_k2 | accuracy=87.40±0.00 | 1 | 1000 | f1_adversarial=82.4±0.0; f1_popular=86.9±0.0; f1_random=89.2±0.0; parse_fail_rate=0.0±0.0 |

### scienceqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_caoc | accuracy=93.60±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_soc_e1 | accuracy=93.10±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_soc_m1 | accuracy=93.20±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_soc_m2 | accuracy=93.10±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_vgc_k1 | accuracy=92.90±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_vgc_k2 | accuracy=93.40±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |

## E15

### amber_d
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_lar | action_accuracy=7130.00±305.12 | 3 | 3000 | — |
| ground_lar2 | action_accuracy=7422.00±406.41 | 5 | 3000 | — |
| ground_lar3 | action_accuracy=7690.00±0.00 | 1 | 3000 | — |
| ground_lar_tl | action_accuracy=7570.00±0.00 | 1 | 3000 | — |

### aokvqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_lar2 | accuracy=88.22±0.61 | 5 | 1000 | parse_fail_rate=0.1±0.1 |
| ground_lar3 | accuracy=87.80±0.00 | 1 | 1000 | parse_fail_rate=0.2±0.0 |

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23_router_oracle | chair_s=32.73±2.53 | 3 | 500 | chair_i=17.0±1.1; ocr_in=43.7±0.3; ovc_in=106.5±5.2; ocr_held=99.6±0.5 |
| ground_gx23_router_random | chair_s=32.53±1.29 | 3 | 500 | chair_i=16.3±0.6; ocr_in=30.9±1.7; ovc_in=157.5±1.4; ocr_held=99.5±0.5 |
| ground_lar | chair_s=34.87±1.27 | 3 | 500 | chair_i=17.7±0.1; ocr_in=39.1±2.9; ovc_in=125.5±19.1; ocr_held=99.5±0.1 |
| ground_lar2 | chair_s=33.88±1.97 | 5 | 500 | chair_i=16.9±0.8; ocr_in=32.3±1.4; ovc_in=148.0±4.7; ocr_held=99.4±0.3 |
| ground_lar3 | chair_s=32.80±0.00 | 1 | 500 | chair_i=15.9±0.0; ocr_in=31.8±0.0; ovc_in=148.2±0.0; ocr_held=99.4±0.0 |
| ground_lar_tl | chair_s=35.00±0.00 | 1 | 500 | chair_i=16.2±0.0; ocr_in=33.0±0.0; ovc_in=136.6±0.0; ocr_held=99.6±0.0 |
| ground_router_learned | chair_s=34.13±0.61 | 3 | 500 | chair_i=17.5±1.1; ocr_in=37.5±1.9; ovc_in=125.9±4.2; ocr_held=99.7±0.3 |
| ground_router_oracle | chair_s=34.13±0.61 | 3 | 500 | chair_i=17.5±1.1; ocr_in=37.5±1.9; ovc_in=125.9±4.2; ocr_held=99.7±0.3 |
| ground_router_random | chair_s=32.93±1.22 | 3 | 500 | chair_i=16.2±1.3; ocr_in=37.2±3.7; ovc_in=128.9±7.8; ocr_held=99.4±0.2 |

### certify
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_lar | ccr=0.00±0.00 | 3 | 200 | — |
| ground_lar2 | ccr=0.00±0.00 | 7 | 200 | — |
| ground_lar3 | ccr=0.00±0.00 | 4 | 200 | — |

### conceptf1
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_lar | concept_f1=4.23±0.09 | 3 | 200 | — |
| ground_lar2 | concept_f1=10.63±2.60 | 9 | 200 | — |
| ground_lar2_shuffled | concept_f1=12.25±0.07 | 2 | 200 | — |
| ground_lar3 | concept_f1=8.78±2.88 | 4 | 200 | — |
| ground_lar_shuffled | concept_f1=4.13±0.00 | 1 | 200 | — |
| ground_lar_tl | concept_f1=4.99±0.00 | 1 | 200 | — |

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23_router_oracle | accuracy=59.73±1.63 | 3 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_gx23_router_random | accuracy=59.80±1.74 | 3 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_lar | accuracy=60.07±0.87 | 3 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_lar2 | accuracy=60.38±0.58 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_lar2_shuffled | accuracy=60.35±0.64 | 2 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_lar3 | accuracy=59.50±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_lar_shuffled | accuracy=59.20±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_lar_tl | accuracy=62.00±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_router_learned | accuracy=61.73±1.02 | 3 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_router_oracle | accuracy=61.70±1.14 | 3 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_router_random | accuracy=61.50±1.08 | 3 | 1000 | parse_fail_rate=0.0±0.0 |

### mmhal
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_lar | hallucination_rate=26.39±0.60 | 3 | 96 | — |
| ground_lar2 | hallucination_rate=24.38±0.57 | 5 | 96 | — |
| ground_lar3 | hallucination_rate=21.88±0.00 | 1 | 96 | — |
| ground_lar_tl | hallucination_rate=25.00±0.00 | 1 | 96 | — |

### mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_lar | accuracy=52.38±0.07 | 3 | 847 | parse_fail_rate=2.0±0.3 |
| ground_lar2 | accuracy=52.21±0.41 | 5 | 847 | parse_fail_rate=1.4±0.3 |
| ground_lar3 | accuracy=52.77±0.00 | 1 | 847 | parse_fail_rate=1.1±0.0 |
| ground_lar_tl | accuracy=53.36±0.00 | 1 | 847 | parse_fail_rate=0.1±0.0 |

### muslr
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_lar2 | accuracy=59.56±0.42 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_lar3 | accuracy=60.00±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |

### okvqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_lar2 | accuracy=70.99±2.65 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_lar3 | accuracy=70.97±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23_router_oracle | accuracy=89.03±0.68 | 3 | 1000 | f1_adversarial=86.9±2.8; f1_popular=87.7±1.0; f1_random=89.8±2.3; parse_fail_rate=0.0±0.0 |
| ground_gx23_router_random | accuracy=89.13±0.71 | 3 | 1000 | f1_adversarial=87.1±2.7; f1_popular=87.7±1.3; f1_random=89.9±2.4; parse_fail_rate=0.0±0.0 |
| ground_lar | accuracy=88.47±0.93 | 3 | 1000 | f1_adversarial=86.9±2.9; f1_popular=86.4±1.6; f1_random=88.4±1.9; parse_fail_rate=0.0±0.0 |
| ground_lar2 | accuracy=88.64±0.46 | 5 | 1000 | f1_adversarial=87.7±1.6; f1_popular=86.9±0.9; f1_random=88.5±2.1; parse_fail_rate=0.0±0.0 |
| ground_lar2_shuffled | accuracy=88.00±0.14 | 2 | 1000 | f1_adversarial=86.6±1.1; f1_popular=87.3±0.9; f1_random=87.5±2.0; parse_fail_rate=0.0±0.0 |
| ground_lar3 | accuracy=88.90±0.00 | 1 | 1000 | f1_adversarial=86.5±0.0; f1_popular=86.1±0.0; f1_random=91.2±0.0; parse_fail_rate=0.0±0.0 |
| ground_lar_shuffled | accuracy=87.90±0.00 | 1 | 1000 | f1_adversarial=84.9±0.0; f1_popular=84.7±0.0; f1_random=90.6±0.0; parse_fail_rate=0.0±0.0 |
| ground_lar_tl | accuracy=87.20±0.00 | 1 | 1000 | f1_adversarial=82.5±0.0; f1_popular=85.4±0.0; f1_random=89.9±0.0; parse_fail_rate=0.0±0.0 |
| ground_router_learned | accuracy=88.90±1.23 | 3 | 1000 | f1_adversarial=87.7±3.2; f1_popular=86.8±2.0; f1_random=88.9±1.5; parse_fail_rate=0.0±0.0 |
| ground_router_oracle | accuracy=88.90±1.23 | 3 | 1000 | f1_adversarial=87.7±3.2; f1_popular=86.8±2.0; f1_random=88.9±1.5; parse_fail_rate=0.0±0.0 |
| ground_router_random | accuracy=88.90±1.23 | 3 | 1000 | f1_adversarial=87.7±3.2; f1_popular=87.0±2.0; f1_random=88.8±1.5; parse_fail_rate=0.0±0.0 |

### scienceqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_lar | accuracy=88.20±0.85 | 3 | 1000 | parse_fail_rate=0.0±0.1 |
| ground_lar2 | accuracy=88.40±1.28 | 5 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_lar3 | accuracy=88.40±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |
| ground_lar_tl | accuracy=93.10±0.00 | 1 | 1000 | parse_fail_rate=0.0±0.0 |

## E19

### amber_d
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23 | action_accuracy=7474.00±335.45 | 5 | 3000 | — |

### amber_g
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23 | generative_task_chair=686.00±76.68 | 5 | 500 | — |

### aokvqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23 | accuracy=88.44±0.34 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23 | chair_s=32.36±2.62 | 5 | 500 | chair_i=16.6±1.1; ocr_in=43.7±1.9; ovc_in=106.9±4.4; ocr_held=99.1±0.8 |

### certify
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23 | ccr=0.00±0.00 | 5 | 200 | — |

### conceptf1
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23 | concept_f1=10.88±0.53 | 5 | 200 | — |

### gqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23 | accuracy=60.06±1.15 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### mmhal
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23 | hallucination_rate=23.12±2.59 | 5 | 96 | — |

### mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23 | accuracy=52.99±0.28 | 5 | 847 | parse_fail_rate=1.0±0.1 |

### muslr
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23 | accuracy=58.82±0.28 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### okvqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23 | accuracy=71.56±2.92 | 5 | 1000 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23 | accuracy=89.12±0.55 | 5 | 1000 | f1_adversarial=87.7±2.3; f1_popular=88.2±1.1; f1_random=89.4±1.7; parse_fail_rate=0.0±0.0 |

### scienceqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23 | accuracy=88.24±1.37 | 5 | 1000 | parse_fail_rate=0.1±0.1 |

## E21

### amber_d
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23_nofusion | action_accuracy=7533.33±325.93 | 3 | 3000 | — |

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23_noscrd | chair_s=33.93±0.42 | 3 | 500 | chair_i=16.7±0.7; ocr_in=31.7±1.5; ovc_in=154.3±5.9; ocr_held=99.3±0.4 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23_agcaoff | accuracy=89.10±0.66 | 3 | 1000 | f1_adversarial=87.0±2.7; f1_popular=87.7±0.9; f1_random=89.9±2.4; parse_fail_rate=0.0±0.0 |
| ground_gx23_nofusion | accuracy=87.53±1.17 | 3 | 1000 | f1_adversarial=85.7±3.5; f1_popular=85.2±0.9; f1_random=87.2±0.9; parse_fail_rate=0.0±0.0 |
| ground_gx23_poeson | accuracy=89.27±0.68 | 3 | 1000 | f1_adversarial=88.0±2.3; f1_popular=87.7±1.3; f1_random=89.4±2.7; parse_fail_rate=0.0±0.0 |

## E23

### slake
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23_generaltbox | accuracy=52.38±0.15 | 5 | 1061 | parse_fail_rate=0.0±0.0 |
| ground_med | accuracy=52.93±0.13 | 5 | 1061 | parse_fail_rate=0.0±0.0 |
| ground_med_th | accuracy=52.89±0.12 | 5 | 1061 | parse_fail_rate=0.0±0.0 |
| ground_med_x | accuracy=54.48±0.07 | 5 | 1061 | parse_fail_rate=0.0±0.0 |
| kg_rag | accuracy=50.80±0.00 | 1 | 1061 | parse_fail_rate=0.0±0.0 |
| opera | accuracy=54.38±0.00 | 1 | 1061 | parse_fail_rate=0.0±0.0 |
| posthoc_verifier | accuracy=52.97±0.00 | 1 | 1061 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=52.97±0.00 | 1 | 1061 | parse_fail_rate=0.0±0.0 |
| spin | accuracy=51.93±0.00 | 1 | 1061 | parse_fail_rate=0.0±0.0 |
| vcd | accuracy=53.44±0.00 | 1 | 1061 | parse_fail_rate=0.0±0.0 |

### vqa_rad
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx23_generaltbox | accuracy=55.25±0.45 | 5 | 451 | parse_fail_rate=0.0±0.0 |
| ground_med | accuracy=55.57±0.12 | 5 | 451 | parse_fail_rate=0.0±0.0 |
| ground_med_th | accuracy=55.61±0.36 | 5 | 451 | parse_fail_rate=0.0±0.0 |
| ground_med_x | accuracy=56.10±0.00 | 5 | 451 | parse_fail_rate=0.0±0.0 |
| kg_rag | accuracy=49.89±0.00 | 1 | 451 | parse_fail_rate=0.0±0.0 |
| opera | accuracy=55.21±0.00 | 1 | 451 | parse_fail_rate=0.0±0.0 |
| posthoc_verifier | accuracy=56.32±0.00 | 1 | 451 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b | accuracy=56.32±0.00 | 1 | 451 | parse_fail_rate=0.0±0.0 |
| spin | accuracy=55.21±0.00 | 1 | 451 | parse_fail_rate=0.0±0.0 |
| vcd | accuracy=54.10±0.00 | 1 | 451 | parse_fail_rate=0.0±0.0 |

## E24

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| analysis_gx23_pope | agree_with_stored=100.00±0.00 | 1 | 1000 | — |

### slake
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| analysis_gxmed_slake | agree_with_stored=100.00±0.00 | 1 | 1061 | — |

## GXDEV

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx21_dev | chair_s=31.00±0.00 | 1 | 200 | chair_i=17.7±0.0; ocr_in=40.5±0.0; ovc_in=112.0±0.0; ocr_held=99.5±0.0 |
| ground_gx22_dev | chair_s=34.50±0.00 | 1 | 200 | chair_i=17.0±0.0; ocr_in=38.5±0.0; ovc_in=118.0±0.0; ocr_held=100.0±0.0 |
| ground_gx22_shuffledL_dev | chair_s=36.00±0.00 | 1 | 200 | chair_i=18.7±0.0; ocr_in=27.5±0.0; ovc_in=165.0±0.0; ocr_held=99.0±0.0 |
| ground_gx22_shuffled_dev | chair_s=34.50±0.00 | 1 | 200 | chair_i=16.0±0.0; ocr_in=42.5±0.0; ovc_in=116.0±0.0; ocr_held=99.5±0.0 |
| ground_gx23_abox_dev | chair_s=32.50±0.00 | 1 | 200 | chair_i=17.0±0.0; ocr_in=41.0±0.0; ovc_in=105.5±0.0; ocr_held=99.0±0.0 |
| ground_gx23_fast2_dev | chair_s=32.50±0.00 | 1 | 200 | chair_i=17.0±0.0; ocr_in=41.0±0.0; ovc_in=105.5±0.0; ocr_held=99.0±0.0 |
| ground_gx23_fast_dev | chair_s=32.50±0.00 | 1 | 200 | chair_i=17.0±0.0; ocr_in=41.0±0.0; ovc_in=105.5±0.0; ocr_held=99.0±0.0 |
| ground_gx23_full_dev | chair_s=32.50±0.00 | 1 | 200 | chair_i=17.0±0.0; ocr_in=41.0±0.0; ovc_in=105.5±0.0; ocr_held=99.0±0.0 |
| ground_gx23_nocrd_dev | chair_s=32.50±0.00 | 1 | 200 | chair_i=16.9±0.0; ocr_in=33.0±0.0; ovc_in=154.0±0.0; ocr_held=99.5±0.0 |
| ground_gx23_nocrdomp_dev | chair_s=32.50±0.00 | 1 | 200 | chair_i=16.9±0.0; ocr_in=33.0±0.0; ovc_in=154.0±0.0; ocr_held=99.5±0.0 |
| ground_gx23_s0_eta0_dev | chair_s=33.50±0.00 | 1 | 200 | chair_i=16.9±0.0; ocr_in=49.0±0.0; ovc_in=94.5±0.0; ocr_held=97.5±0.0 |
| ground_gx23_s0_eta0_tau03_dev | chair_s=32.50±0.00 | 1 | 200 | chair_i=17.0±0.0; ocr_in=41.0±0.0; ovc_in=105.5±0.0; ocr_held=99.0±0.0 |
| ground_gx_dev | chair_s=32.50±0.00 | 1 | 200 | chair_i=18.2±0.0; ocr_in=35.5±0.0; ovc_in=143.5±0.0; ocr_held=99.0±0.0 |
| ground_gx_shuffled_dev | chair_s=32.50±0.00 | 1 | 200 | chair_i=16.9±0.0; ocr_in=33.5±0.0; ovc_in=128.0±0.0; ocr_held=100.0±0.0 |
| ground_lar2_dev | chair_s=32.00±0.00 | 1 | 200 | chair_i=16.2±0.0; ocr_in=29.5±0.0; ovc_in=161.0±0.0; ocr_held=100.0±0.0 |
| gx22_B22sc0321_dev | chair_s=31.50±0.00 | 1 | 200 | chair_i=15.6±0.0; ocr_in=37.5±0.0; ovc_in=130.0±0.0; ocr_held=100.0±0.0 |
| gx22_B22sc0500_dev | chair_s=36.00±0.00 | 1 | 200 | chair_i=18.3±0.0; ocr_in=30.0±0.0; ovc_in=170.5±0.0; ocr_held=100.0±0.0 |
| gx22_B22sc0520_dev | chair_s=33.00±0.00 | 1 | 200 | chair_i=16.1±0.0; ocr_in=32.0±0.0; ovc_in=135.5±0.0; ocr_held=99.0±0.0 |
| gx22_B22sc0721_dev | chair_s=33.00±0.00 | 1 | 200 | chair_i=16.1±0.0; ocr_in=41.5±0.0; ovc_in=107.0±0.0; ocr_held=99.5±0.0 |
| gx22_C22ceta0_dev | chair_s=29.50±0.00 | 1 | 200 | chair_i=15.1±0.0; ocr_in=37.0±0.0; ovc_in=119.5±0.0; ocr_held=99.5±0.0 |
| gx22_C22clam0_dev | chair_s=33.50±0.00 | 1 | 200 | chair_i=17.7±0.0; ocr_in=39.0±0.0; ovc_in=120.5±0.0; ocr_held=100.0±0.0 |
| gx22_C22clam1_dev | chair_s=32.00±0.00 | 1 | 200 | chair_i=16.3±0.0; ocr_in=36.0±0.0; ovc_in=121.0±0.0; ocr_held=99.5±0.0 |
| gx22_C22clam2_dev | chair_s=34.00±0.00 | 1 | 200 | chair_i=17.8±0.0; ocr_in=36.5±0.0; ovc_in=116.0±0.0; ocr_held=99.0±0.0 |
| qwen_dev | chair_s=38.50±0.00 | 1 | 200 | chair_i=19.3±0.0; ocr_in=36.0±0.0; ovc_in=145.0±0.0; ocr_held=99.5±0.0 |
| spin_fixed_dev | chair_s=10.00±0.00 | 1 | 20 | chair_i=4.2±0.0; ocr_in=45.0±0.0; ovc_in=150.0±0.0; ocr_held=100.0±0.0 |

### certify
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx22_dev | ccr=0.00±0.00 | 1 | 100 | — |
| ground_gx22_shuffledL_dev | ccr=0.00±0.00 | 1 | 100 | — |
| ground_gx22_shuffled_dev | ccr=0.00±0.00 | 1 | 100 | — |
| ground_gx23_s0_dev | ccr=0.00±0.00 | 1 | 100 | — |
| ground_gx23_shuffled_s0_dev | ccr=0.00±0.00 | 1 | 100 | — |
| ground_gx_dev | ccr=0.00±0.00 | 1 | 100 | — |
| ground_gx_shuffled_dev | ccr=0.00±0.00 | 1 | 100 | — |

### gqa_dev
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx21_dev | accuracy=75.60±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |
| ground_gx22_dev | accuracy=74.40±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |
| ground_gx22_shuffled_dev | accuracy=73.80±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |
| ground_gx23_fusion_dev | accuracy=74.80±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |
| ground_gx23_nofusion_dev | accuracy=75.20±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |
| ground_gx_dev | accuracy=74.00±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |
| ground_gx_shuffled_dev | accuracy=74.60±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |
| ground_lar2_dev | accuracy=77.00±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |
| qwen_dev | accuracy=75.00±0.00 | 1 | 500 | parse_fail_rate=0.0±0.0 |

### mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx21_dev | accuracy=49.46±0.00 | 1 | 279 | parse_fail_rate=2.5±0.0 |
| ground_gx22_dev | accuracy=48.75±0.00 | 1 | 279 | parse_fail_rate=0.7±0.0 |
| ground_gx22_shuffled_dev | accuracy=51.25±0.00 | 1 | 279 | parse_fail_rate=0.7±0.0 |
| ground_gx_dev | accuracy=49.10±0.00 | 1 | 279 | parse_fail_rate=0.7±0.0 |
| ground_gx_shuffled_dev | accuracy=47.67±0.00 | 1 | 279 | parse_fail_rate=0.0±0.0 |
| ground_lar2_dev | accuracy=48.75±0.00 | 1 | 279 | parse_fail_rate=0.0±0.0 |
| qwen_dev | accuracy=48.75±0.00 | 1 | 279 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| qwen_chk_dev | accuracy=80.00±0.00 | 1 | 100 | f1_adversarial=77.4±0.0; f1_popular=94.7±0.0; f1_random=66.7±0.0; parse_fail_rate=0.0±0.0 |
| spin_nosupp2_dev | accuracy=80.00±0.00 | 1 | 100 | f1_adversarial=77.4±0.0; f1_popular=94.7±0.0; f1_random=66.7±0.0; parse_fail_rate=0.0±0.0 |
| spin_nosupp_dev | accuracy=65.00±0.00 | 1 | 100 | f1_adversarial=58.1±0.0; f1_popular=78.8±0.0; f1_random=59.5±0.0; parse_fail_rate=0.0±0.0 |

### presence_dev
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx21_dev | accuracy=90.83±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx22_dev | accuracy=90.17±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx22_fused2_dev | accuracy=91.67±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx22_fused4_dev | accuracy=94.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx22_fused_dev | accuracy=92.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx22_shuffledL_fused4_dev | accuracy=93.33±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx22_shuffled_dev | accuracy=89.33±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx22_shuffled_fused2_dev | accuracy=91.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx22_shuffled_fused4_dev | accuracy=94.67±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx22_shuffled_fused_dev | accuracy=91.83±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx23_abox_dev | accuracy=93.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx23_fast2_dev | accuracy=93.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx23_fast_dev | accuracy=93.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx23_full_dev | accuracy=93.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx23_nocrd_dev | accuracy=93.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx23_nocrdomp_dev | accuracy=93.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx23_s0_fused_dev | accuracy=94.33±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx23_shuffled_s0_fused_dev | accuracy=93.00±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx_dev | accuracy=91.17±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx_shuffled_dev | accuracy=90.17±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_lar2_abox_dev | accuracy=90.00±0.00 | 1 | 100 | parse_fail_rate=0.0±0.0 |
| ground_lar2_aboxzs1_dev | accuracy=91.00±0.00 | 1 | 100 | parse_fail_rate=0.0±0.0 |
| ground_lar2_aboxzs_dev | accuracy=90.00±0.00 | 1 | 100 | parse_fail_rate=0.0±0.0 |
| ground_lar2_dev | accuracy=92.42±0.59 | 2 | 100 | parse_fail_rate=0.0±0.0 |
| gx22_C22eta05_dev | accuracy=95.00±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_C22eta0_dev | accuracy=94.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_C22eta2_dev | accuracy=94.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_C22eta4_dev | accuracy=94.17±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_C22lam0_dev | accuracy=94.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_C22lam1_dev | accuracy=94.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_C22lam2_dev | accuracy=94.33±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_C22tau05_dev | accuracy=94.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_DAa4s05d0 | accuracy=87.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_DAa4s05d02 | accuracy=87.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_DAa4s05d03 | accuracy=87.67±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_DAa4s06d0 | accuracy=85.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_DAa4s06d02 | accuracy=85.67±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_DAa4s06d03 | accuracy=85.67±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_DAa8s05d0 | accuracy=76.00±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_DAa8s05d02 | accuracy=76.00±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_DAa8s05d03 | accuracy=76.17±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_DAa8s06d0 | accuracy=69.67±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_DAa8s06d02 | accuracy=70.00±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_DAa8s06d03 | accuracy=70.00±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| gx22_DAbase | accuracy=92.83±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| qwen_dev | accuracy=92.33±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |

### presence_dev_hyper
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_gx22_fused4_dev | accuracy=92.33±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx22_shuffledL_fused4_dev | accuracy=92.67±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx23_s0_fused_dev | accuracy=92.67±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| ground_gx23_shuffled_s0_fused_dev | accuracy=92.50±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |
| qwen_dev | accuracy=92.83±0.00 | 1 | 600 | parse_fail_rate=0.0±0.0 |

### slake_dev
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_med_lam0.0_dev | accuracy=54.23±0.00 | 1 | 1053 | parse_fail_rate=0.0±0.0 |
| ground_med_lam0.5_dev | accuracy=54.32±0.00 | 1 | 1053 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b_dev | accuracy=54.04±0.00 | 1 | 1053 | parse_fail_rate=0.0±0.0 |

### vqa_rad_dev
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_med_x_lam0.0_dev | accuracy=55.04±0.00 | 1 | 734 | parse_fail_rate=0.0±0.0 |
| ground_med_x_lam0.5_dev | accuracy=54.90±0.00 | 1 | 734 | parse_fail_rate=0.0±0.0 |
| qwen2_5_vl_7b_dev | accuracy=54.77±0.00 | 1 | 734 | parse_fail_rate=0.0±0.0 |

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

### calib_scienceqa
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| qwen2_5_vl_7b | brier=3.61±0.00 | 1 | 12 | — |

### captions
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| opera | chair_s=0.00±0.00 | 1 | 3 | chair_i=0.0±0.0; ocr_in=100.0±0.0; ovc_in=0.0±0.0; ocr_held=100.0±0.0 |
| spin_r70_m08 | chair_s=0.00±0.00 | 1 | 8 | chair_i=0.0±0.0; ocr_in=100.0±0.0; ovc_in=0.0±0.0; ocr_held=100.0±0.0 |
| spin_r90_m50 | chair_s=0.00±0.00 | 1 | 8 | chair_i=0.0±0.0; ocr_in=100.0±0.0; ovc_in=0.0±0.0; ocr_held=100.0±0.0 |
| vcd | chair_s=50.00±0.00 | 1 | 4 | chair_i=20.0±0.0; ocr_in=0.0±0.0; ovc_in=200.0±0.0; ocr_held=100.0±0.0 |

### conceptf1
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_no_lora | concept_f1=0.00±0.00 | 1 | 8 | — |

### mmmu
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| qwen2_5_vl_7b | accuracy=50.00±0.00 | 1 | 18 | parse_fail_rate=0.0±0.0 |

### pope
| model | primary (mean±std) | seeds | n/run | extras |
|---|---|---|---|---|
| ground_smoke | accuracy=75.00±0.00 | 1 | 20 | f1_adversarial=66.7±0.0; f1_popular=80.0±0.0; f1_random=50.0±0.0; parse_fail_rate=0.0±0.0 |
| kg_rag | accuracy=87.50±0.00 | 1 | 8 | f1_adversarial=100.0±0.0; f1_popular=100.0±0.0; f1_random=66.7±0.0; parse_fail_rate=0.0±0.0 |
| mplug_owl3_7b | accuracy=83.33±0.00 | 1 | 12 | f1_adversarial=100.0±0.0; f1_popular=100.0±0.0; f1_random=50.0±0.0; parse_fail_rate=0.0±0.0 |
| mrmkg | accuracy=87.50±0.00 | 1 | 8 | f1_adversarial=100.0±0.0; f1_popular=100.0±0.0; f1_random=66.7±0.0; parse_fail_rate=0.0±0.0 |
| opera | accuracy=81.25±8.84 | 2 | 8 | f1_adversarial=100.0±0.0; f1_popular=83.3±23.6; f1_random=50.0±70.7; parse_fail_rate=0.0±0.0 |
| smoke_llava_ground | accuracy=85.00±0.00 | 1 | 20 | f1_adversarial=85.7±0.0; f1_popular=80.0±0.0; f1_random=80.0±0.0; parse_fail_rate=0.0±0.0 |
| spin | accuracy=78.12±11.97 | 4 | 16 | f1_adversarial=96.4±7.1; f1_popular=58.3±41.9; f1_random=46.7±50.3; parse_fail_rate=0.0±0.0 |
| spin_null | accuracy=75.00±0.00 | 1 | 16 | f1_adversarial=66.7±0.0; f1_popular=100.0±0.0; f1_random=50.0±0.0; parse_fail_rate=0.0±0.0 |
| vcd | accuracy=81.67±0.00 | 1 | 60 | f1_adversarial=85.7±0.0; f1_popular=90.9±0.0; f1_random=62.5±0.0; parse_fail_rate=0.0±0.0 |
