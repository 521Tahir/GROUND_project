**Table 9.** Routing comparisons on matched seeds 0-2 (inference-time GROUND_ROUTER_MODE on the deployed checkpoints; v4.2.5 runtime).

| Method | POPE-A F1↑ | GQA↑ | CHAIR_s↓ |
|---|---|---|---|
| learned router (deployed checkpoints, seeds 0-2, v4.2.5 runtime) | 86.9±2.8 (3) | **59.8±1.5 (3)** | 32.7±2.5 (3) |
| oracle concepts (gold concepts fed to the router) | 86.9±2.8 (3) | 59.8±1.6 (3) | 32.7±2.5 (3) |
| random concepts | **87.1±2.7 (3)** | 59.7±1.7 (3) | **32.5±1.3 (3)** |

- The oracle row is identical to the learned row on all three metrics: the oracle substitution changes concept support only where the deployed router already routes correctly at the emitting position; see E6.