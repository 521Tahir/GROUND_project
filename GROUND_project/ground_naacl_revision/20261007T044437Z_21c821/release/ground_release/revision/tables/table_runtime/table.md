```
Method                                                          ms/token ↓      tokens/s ↑    prefill ms ↓       peak GB ↓        GPUs
Qwen2.5-VL-7B (backbone)                                       25.1±0.0(3)     38.2±0.1(3)    197.4±1.0(3)     15.6±0.0(3)       8,6,8
GROUND deployed (η=0 fast path, v4.2.5 run)                    37.9±0.0(3)     25.2±0.0(3)    337.9±0.7(3)     17.0±0.0(3)       8,8,8
GROUND earlier implementation (zero step computed)            120.5±0.0(1)      8.1±0.0(1)    443.1±0.0(1)     17.0±0.0(1)           6
VCD                                                            50.0±0.2(3)     19.1±0.1(3)    465.8±2.3(3)     15.8±0.0(3)       9,9,9
OPERA                                                          66.1±0.0(3)     13.3±0.0(3)    852.1±0.4(3)     16.4±0.0(3)       9,9,9
SPIN                                                           28.9±0.1(3)     33.2±0.1(3)    201.1±0.7(3)     15.6±0.0(3)       9,9,9
Post-hoc verifier                                              36.4±0.0(3)     26.4±0.0(3)    194.3±0.1(3)     15.6±0.0(3)       9,9,9
GROUND deployed v4.2.7 config A, η=0 (E11b)                    29.4±0.1(3)     32.1±0.1(3)    340.7±1.5(3)     17.0±0.0(3)       7,7,7
GROUND v4.2.7 config A, POES η×1 (E11b)                       111.5±2.1(3)      8.8±0.2(3)    469.5±5.4(3)     17.0±0.0(3)       8,7,8
LLaVA-1.5-7B backbone (E11b)                                   25.5±0.1(3)     37.8±0.2(3)    114.2±1.0(3)     13.6±0.0(3)       6,9,6
LLaVA-1.5 + GROUND config A, η=0 (E11b)                        31.3±0.1(3)     29.6±0.1(3)    297.5±2.2(3)     15.3±0.0(3)       5,7,9
```

Batch 1, 20 COCO images, 256 new tokens, bf16 backbone, fp32 geometry, GPU-synchronised timing; E11 on an idle A6000; E11b cards may be shared with other users' processes (upper bounds).
