# E11b — inference cost of the deployed v4.2.7 path (η = 0) vs nonzero POES (η×1)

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
```

Batch 1, 20 COCO images, 256 new tokens, bf16 backbone, fp32 geometry, GPU-synchronised timing; E11 on an idle A6000; E11b cards may be shared with other users' processes (upper bounds).

Config A (no S-CRD) at η = 0: 29.4 ms/token, 32.1 tokens/s, prefill 341 ms, 17.0 GB (3 repeats, GPU 7 shared with another user's process → upper bound). POES η×1: 111.5 ± 2.1 ms/token, 8.8 tokens/s, prefill 470 ms — the gradient pullback costs ≈ 3.8× decode latency; the deployed path pays prefill (+73%) for the ABox lens and ≈ 17% decode overhead over the backbone (25.1 ms/token, idle card).
