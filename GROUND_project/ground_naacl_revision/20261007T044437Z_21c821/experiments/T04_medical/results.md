# T04 — medical transfer

```
Method                                                             VQA-RAD acc       SLAKE acc     n (VQA-RAD/SLAKE)
Qwen2.5-VL-7B (frozen)                                             56.3±0.0(1)     53.0±0.0(1)           [451, 1061]
VCD                                                                54.1±0.0(1)     53.4±0.0(1)           [451, 1061]
OPERA                                                              55.2±0.0(1)     54.4±0.0(1)           [451, 1061]
SPIN                                                               55.2±0.0(1)     51.9±0.0(1)           [451, 1061]
KG/Ontology-RAG                                                    49.9±0.0(1)     50.8±0.0(1)           [451, 1061]
Post-hoc DL verifier                                               56.3±0.0(1)     53.0±0.0(1)           [451, 1061]
GROUND medical, legacy claim rule (E23)                            55.5±0.6(5)     53.1±0.1(5)           [451, 1061]
GROUND medical, v4.2.7 claim rule, fusion not refit (E23b)         55.6±0.1(5)     53.1±0.1(5)           [451, 1061]
GROUND medical variant `ground_med` (E23; see Table XVII caption)     55.6±0.1(5)     52.3±1.3(5)           [451, 1061]
GROUND medical variant `ground_med_x` (E23)                        56.1±0.0(5)     54.5±0.0(5)           [451, 1061]
```

Baseline rows are frozen decoders (harness seeds). The reviewed PDF's Table 4 (55.3→56.1, 53.0→54.5) does not match these runs. Keep medical transfer out of the main conclusions.
