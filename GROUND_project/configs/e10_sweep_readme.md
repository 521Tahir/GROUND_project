# E10 inference-time sweep (dev-set selection — never on test)
Dev set: 500 GQA train_balanced samples from the training COMPLEMENT
(indices beyond the train-mix window; never appear in any eval subset).
Knobs on the DEPLOYED checkpoint (no retraining): lambda in {0,0.25,0.5,1,2},
top_k in {4,8,16}, beta0 in {2,4,8}. Winner evaluated ONCE on the standard
test cells; selection basis recorded here per R3/anti-tuning discipline.
