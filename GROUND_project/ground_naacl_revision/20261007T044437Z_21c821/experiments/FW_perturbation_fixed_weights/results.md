# Fixed-weight ontology perturbations (Figure 4 repeats; seeds 0-2)

```
T-Box variant                       POPE acc       POPE-A F1         GQA acc
full (deployed logic)            89.9±0.7(3)     87.7±2.8(3)     59.8±1.5(3)
cov25                            90.2±0.8(3)     88.1±2.7(3)     59.8±1.5(3)
cov50                            90.0±0.9(3)     87.8±2.9(3)     59.8±1.5(3)
cov75                            90.0±0.9(3)     87.9±2.8(3)     59.8±1.5(3)
cor10                            89.8±1.0(3)     87.5±3.1(3)     59.8±1.5(3)
cor20                            90.0±0.9(3)     87.8±2.6(3)     59.8±1.5(3)
```

These perturb only the logic consumed at inference (closures, axiom index, disjointness oracle); the retrained single-seed E09 variants (Stage-I + Stage-II per T-Box) remain the other arm of Figure 4. Missing knowledge (cov*) and incorrect constraints (cor*) are separate conditions.
