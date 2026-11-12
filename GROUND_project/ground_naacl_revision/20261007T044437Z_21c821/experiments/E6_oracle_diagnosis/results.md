# E6 — oracle diagnosis (POPE, seeds 0-2)

```
Control                                                                               POPE acc       POPE-R F1       POPE-P F1       POPE-A F1     POPE-A prec      POPE-A rec        yes-rate      AMBER-d F1
GROUND deployed (learned router, lens ABox; v4.2.7)                                90.0±0.7(5)     91.1±1.5(5)     89.5±1.3(5)     88.3±2.2(5)     88.1±3.2(5)     88.5±2.1(5)     46.6±1.5(5)     87.1±0.6(5)
  oracle CONCEPT SUPPORT only (gold image concepts as routed ids, uniform weights; lens ABox)     89.9±0.8(3)     91.5±1.7(3)     88.8±1.2(3)     87.9±2.8(3)     87.6±4.4(3)     88.4±2.9(3)     46.1±1.8(3)             n/a
  oracle ABox only (gold COCO boxes replace the lens; learned router)              90.5±0.8(3)     91.7±2.2(3)     89.9±1.2(3)     88.2±2.5(3)     89.2±4.9(3)     87.3±2.4(3)     45.5±1.8(3)             n/a
  oracle concept support + oracle ABox (combined, justified oracle)                90.5±0.7(3)     91.7±2.2(3)     89.9±1.0(3)     88.4±2.4(3)     89.6±4.7(3)     87.3±2.4(3)     45.5±1.7(3)             n/a
  legacy 'oracle concepts' row (inert: gold yes/no text has no concept; = learned)     89.0±0.7(3)     89.8±2.3(3)     87.7±1.0(3)     86.9±2.8(3)     90.3±4.9(3)     83.9±2.8(3)     43.3±1.8(3)             n/a
  legacy 'oracle ABox' row (POPE keys mismatched: gold boxes empty)                89.0±0.9(3)     88.5±1.8(3)     87.4±2.2(3)     87.7±2.6(3)     93.8±3.2(3)     82.3±2.7(3)     41.5±1.2(3)             n/a
  random concepts (v4.2.5, E15)                                                    89.1±0.7(3)     89.9±2.4(3)     87.7±1.3(3)     87.1±2.7(3)     90.7±5.1(3)     83.9±2.8(3)     43.3±1.7(3)             n/a
GROUND legacy runtime (v4.2.5)                                                     89.1±0.6(5)     89.4±1.7(5)     88.2±1.1(5)     87.7±2.3(5)     90.7±3.6(5)     84.9±2.6(5)     44.0±1.6(5)     87.4±0.7(5)
Frozen backbone                                                                    87.6±0.8(5)     87.0±1.4(5)     85.8±1.5(5)     86.3±2.8(5)     93.1±2.7(5)     80.5±4.0(5)     41.0±1.6(5)     87.4±0.5(5)
```

- GROUND deployed (learned router, lens ABox; v4.2.7): deployed
-   oracle CONCEPT SUPPORT only (gold image concepts as routed ids, uniform weights; lens ABox): GROUND_ROUTER_MODE=oracle + FROM_ABOX, ABox disabled
-   oracle ABox only (gold COCO boxes replace the lens; learned router): GROUND_ORACLE_ABOX, keys fixed
-   oracle concept support + oracle ABox (combined, justified oracle): 
-   legacy 'oracle concepts' row (inert: gold yes/no text has no concept; = learned): v4.2.5, E15
-   legacy 'oracle ABox' row (POPE keys mismatched: gold boxes empty): v4.2.5, E37
-   random concepts (v4.2.5, E15): 
- GROUND legacy runtime (v4.2.5): 
- Frozen backbone: 

All rows: same backbone, same benchmark files/harness/seeds; controls' fusion coefficients fitted on the same DEV pool (presence_dev n=600) with the same procedure; inference knobs frozen. Visual evidence (image) is never removed.
