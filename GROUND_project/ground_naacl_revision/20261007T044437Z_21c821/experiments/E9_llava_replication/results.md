# E9 — second-backbone replication (LLaVA-1.5-7B; retrained transfer: Stage-II modules trained per backbone; ontology and benchmarks fixed)

```
Control                                                                               POPE acc       POPE-R F1       POPE-P F1       POPE-A F1     POPE-A prec      POPE-A rec        yes-rate      AMBER-d F1         CHAIR_s         CHAIR_i             GQA            MMMU
LLaVA-1.5-7B frozen backbone                                                       85.7±1.5(5)     86.1±2.6(5)     85.0±1.1(5)     81.9±4.2(5)     87.8±4.4(5)     76.9±4.2(5)     41.7±0.5(5)     76.3±1.0(5)     49.1±1.3(5)     25.3±0.6(5)     59.0±0.9(5)     36.1±0.0(5)
LLaVA-1.5 + GROUND, legacy runtime (v4.2.5, E06)                                   86.1±0.8(5)     90.7±2.0(5)     85.3±1.1(5)     82.7±3.7(5)     78.8±3.8(5)     87.1±3.8(5)     50.5±0.9(5)             n/a     48.9±0.9(5)     25.6±0.3(5)     59.0±0.9(5)     35.8±0.7(5)
LLaVA-1.5 + GROUND, v4.2.7 claim rule (DEV-refit fusion)                           86.1±1.6(5)     87.4±2.7(5)     85.2±1.3(5)     82.6±4.3(5)     86.7±3.8(5)     78.9±4.8(5)     43.2±0.3(5)     76.4±0.9(5)     48.9±0.9(5)     25.6±0.3(5)     59.0±0.9(5)     35.8±0.7(5)
Qwen2.5-VL-7B frozen backbone                                                      87.6±0.8(5)     87.0±1.4(5)     85.8±1.5(5)     86.3±2.8(5)     93.1±2.7(5)     80.5±4.0(5)     41.0±1.6(5)     87.4±0.5(5)     33.4±2.1(5)     16.8±0.7(5)     60.2±1.4(5)     52.7±0.0(5)
Qwen2.5-VL + GROUND deployed (v4.2.7)                                              90.0±0.7(5)     91.1±1.5(5)     89.5±1.3(5)     88.3±2.2(5)     88.1±3.2(5)     88.5±2.1(5)     46.6±1.5(5)     87.1±0.6(5)             n/a             n/a     60.1±1.1(5)     53.0±0.3(5)
```

- LLaVA-1.5-7B frozen backbone: 0 trainable
- LLaVA-1.5 + GROUND, legacy runtime (v4.2.5, E06): lens L28; fusion 0.713/1.516/0.004
- LLaVA-1.5 + GROUND, v4.2.7 claim rule (DEV-refit fusion): same checkpoints llava_gx23_s0-4; captions = config B (S-CRD gamma_O=8, not re-selected on LLaVA DEV); GQA/MMMU reused from E06 (claim rule does not touch reasoning)
- Qwen2.5-VL-7B frozen backbone: 
- Qwen2.5-VL + GROUND deployed (v4.2.7): 

All rows: same backbone, same benchmark files/harness/seeds; controls' fusion coefficients fitted on the same DEV pool (presence_dev n=600) with the same procedure; inference knobs frozen. Visual evidence (image) is never removed.
