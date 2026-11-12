# Paper patch — new benchmark and result (numbers come from paper_tables/ontocontrol.tex and ontocontrol/FIVE_SEED_RESULTS.json; none typed here)

**Abstract (replace the claim "highest reported mean on all seven hallucination measures and six reasoning benchmarks", which the runs do not support):**
"... We show that the decisive advantage of an explicit ontology inside an MLLM arises when the ontology carries knowledge the model cannot have. On a new
benchmark of user-specified, multi-level and counterfactually redefined categories, GROUND compiles the ontology with a Description-Logic reasoner into
cached, grounded leaf evidence and obeys the supplied semantics even where they contradict the model's prior, outperforming ontology-in-context and
LLM-compiled tool-use baselines that use the same backbone and the same visual evidence. On standard benchmarks built from everyday categories, the
ontology adds no measurable information beyond the backbone's own verification; we report these results in full."

**Experimental section — new subsection "OntoControl: obeying a user ontology".** Images: 150 development / 300 untouched test COCO images (disjoint
pools, grouped by image). User ontology: 12 depth-1, 6 depth-2, 4 depth-3 nonce categories and 7 standard words redefined by removing 1-2 and adding 2
members; a separate control instance keeps the standard definitions. Gold: COCO instances compiled through the user ontology. Prior-conflict cases: the
image contains only removed members (gold no) or only added members (gold yes). Baselines (same Qwen2.5-VL-7B): no definitions; the reasoner's flattened member list in context; the backbone compiling the rules
itself and then using GROUND's grounded evidence (VisProg-style). All thresholds fitted on development images.

**Results paragraph template.** Report Table (paper_tables/ontocontrol.tex); the paired image-clustered differences vs the LLM-compiled baseline overall,
at depth 2-3 and on prior-conflict cases; the shuffled-ontology collapse; the standard-taxonomy tie; cost (lens variant: zero per-question passes).
**Limitations to state.** COCO leaf vocabulary (80 concepts); EL inclusions only; logical conformance is not visual truth; the benchmark is new and
built by the authors (release it with the generator and seed).
