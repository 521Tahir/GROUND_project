# E2 — matched controls under the v4.2.7 claim rule

```
Control                                                                               POPE acc       POPE-R F1       POPE-P F1       POPE-A F1     POPE-A prec      POPE-A rec        yes-rate      AMBER-d F1
Frozen backbone Qwen2.5-VL-7B (no training)                                        87.6±0.8(5)     87.0±1.4(5)     85.8±1.5(5)     86.3±2.8(5)     93.1±2.7(5)     80.5±4.0(5)     41.0±1.6(5)     87.4±0.5(5)
Evidence-only binary fusion, no T-Box closure/conflict (lens + DEV-refit fusion; v4.2.7)     89.8±0.9(5)     90.7±1.5(5)     89.4±1.6(5)     88.2±2.2(5)     88.6±3.4(5)     87.9±1.9(5)     46.1±1.4(5)     87.2±0.7(5)
Generic learned write-back correction (E35 ckpts; DEV-refit fusion; v4.2.7)        89.9±0.6(3)     91.4±2.0(3)     88.3±1.4(3)     88.0±3.4(3)     89.3±5.3(3)     86.8±1.9(3)     45.2±2.0(3)     87.2±1.2(3)
LoRA-only, same data/budget (E35; no claim branch)                                 87.9±0.8(3)     88.3±1.8(3)     87.4±1.4(3)     84.4±2.6(3)     90.2±3.0(3)     79.4±4.6(3)     41.9±1.8(3)     85.8±0.9(3)
GROUND deployed (v4.2.7, config A)                                                 90.0±0.7(5)     91.1±1.5(5)     89.5±1.3(5)     88.3±2.2(5)     88.1±3.2(5)     88.5±2.1(5)     46.6±1.5(5)     87.1±0.6(5)
  GROUND w/o claim fusion (inference-only)                                         87.5±1.2(3)     87.2±0.9(3)     85.2±0.9(3)     85.7±3.5(3)     93.3±3.6(3)     79.3±4.6(3)     40.0±1.0(3)     87.2±0.5(3)
GROUND legacy runtime (v4.2.5)                                                     89.1±0.6(5)     89.4±1.7(5)     88.2±1.1(5)     87.7±2.3(5)     90.7±3.6(5)     84.9±2.6(5)     44.0±1.6(5)     87.4±0.7(5)
  no T-Box, legacy runtime (E29, v4.2.5)                                           89.2±0.6(5)     89.4±1.9(5)     88.0±1.1(5)     88.0±2.1(5)     91.1±3.5(5)     85.1±2.0(5)     43.9±1.6(5)     87.4±0.6(3)
  write-back, legacy claim path (E35, v4.2.5)                                      89.4±1.2(3)     90.5±2.1(3)     87.8±1.7(3)     87.6±3.5(3)     89.5±5.8(3)     86.0±1.6(3)     44.5±1.6(3)     87.2±0.9(3)
```

- Frozen backbone Qwen2.5-VL-7B (no training): 0 trainable
- Evidence-only binary fusion, no T-Box closure/conflict (lens + DEV-refit fusion; v4.2.7): 20.7 M GROUND modules (same checkpoints)
- Generic learned write-back correction (E35 ckpts; DEV-refit fusion; v4.2.7): write-back matrices + router/projection (E35)
- LoRA-only, same data/budget (E35; no claim branch): LoRA r=64 on q,k,v,o,gate,up,down
- GROUND deployed (v4.2.7, config A): 20.7 M (router 2.18 M, projection 0.92 M, AGCA 15.42 M, vis_router 2.18 M)
-   GROUND w/o claim fusion (inference-only): same checkpoints
- GROUND legacy runtime (v4.2.5): same checkpoints
-   no T-Box, legacy runtime (E29, v4.2.5): same checkpoints
-   write-back, legacy claim path (E35, v4.2.5): 

All rows: same backbone, same benchmark files/harness/seeds; controls' fusion coefficients fitted on the same DEV pool (presence_dev n=600) with the same procedure; inference knobs frozen. Visual evidence (image) is never removed.
