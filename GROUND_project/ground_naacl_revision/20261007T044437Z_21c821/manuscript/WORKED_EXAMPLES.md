# Worked examples (instrumented POPE claim path, deployed v4.2.7 rule; source: E24/E24_gx23s_pope_analysis_s0/rows.jsonl)

## A. Same-entity conflict — the witness entity carries evidence for a concept that is closed-disjoint with the queried concept, so its evidence is discounted (Eq. 14)

- Question: *Is there a person in the image?* (gold yes); backbone answered **no**, GROUND answered **Yes** (outcome vs backbone: fixed)
  - image ABox entities: e0:blue (q=0.96), e1:b-52 (q=0.94), e2:a (q=1.00), e3:girl (q=0.99), e4:road (q=0.99), e5:b-52 (q=0.99), e6:end (q=0.98), e7:road (q=0.97) …
  - queried concept `person` (ancestors ['organism', 'living thing', 'whole', 'object']); evidence source entity; witness entity 3 with q = 0.9925298690795898 and same-entity conflict = 0.3682159185409546 (conflicting concept: 3; λ_c = 1.0; mode entity_strict); cross-entity disjoint evidence present but ignored by Eq. 14: 10 entries
  - s∃ = q − λ_c·conflict = 0.6243139505386353; LM margin m_t = -0.375; fused P(yes) = 0.801

- Question: *Is there an orange in the image?* (gold yes); backbone answered **no**, GROUND answered **Yes** (outcome vs backbone: fixed)
  - image ABox entities: e0:needle (q=0.88), e1:tree (q=0.93), e2:snow (q=0.99), e3:snow (q=0.98), e4:ski (q=0.97), e5:snow (q=1.00), e6:snow (q=0.99), e7:cast (q=0.98) …
  - queried concept `orange` (ancestors ['citrus', 'edible fruit', 'fruit', 'reproductive structure']); evidence source entity; witness entity 8 with q = 0.4782002866268158 and same-entity conflict = 0.9714674353599548 (conflicting concept: 8; λ_c = 1.0; mode entity_strict); cross-entity disjoint evidence present but ignored by Eq. 14: 23 entries
  - s∃ = q − λ_c·conflict = -0.49326714873313904; LM margin m_t = -0.874; fused P(yes) = 0.531


## B. Different-entity coexistence — a disjoint concept is present on ANOTHER entity; Eq. 14 ignores it and the witness keeps its evidence

- Question: *Is there a car in the image?* (gold yes); backbone answered **no**, GROUND answered **Yes** (outcome vs backbone: fixed)
  - image ABox entities: e0:bus (q=0.97), e1:bus (q=0.95), e2:van (q=0.99), e3:tree (q=0.99), e4:tree (q=0.97), e5:black (q=0.97), e6:bus (q=0.97), e7:bus (q=0.95) …
  - queried concept `car` (ancestors ['motor vehicle', 'self-propelled vehicle', 'wheeled vehicle', 'vehicle']); evidence source entity; witness entity 2 with q = 0.514190673828125 and same-entity conflict = 0.0 (conflicting concept: 2; λ_c = 1.0; mode entity_strict); cross-entity disjoint evidence present but ignored by Eq. 14: 4 entries
  - s∃ = q − λ_c·conflict = 0.514190673828125; LM margin m_t = -0.374; fused P(yes) = 0.786

- Question: *Is there a dining table in the image?* (gold no); backbone answered **yes**, GROUND answered **Yes** (outcome vs backbone: both_wrong)
  - image ABox entities: e0:yellow (q=0.98), e1:open (q=0.99), e2:black (q=0.99), e3:eating (q=0.91), e4:a (q=0.98), e5:a (q=0.96), e6:shirt (q=0.95), e7:shirt (q=0.94) …
  - queried concept `dining table` (ancestors ['furniture', 'instrumentality', 'artifact', 'whole']); evidence source entity; witness entity 22 with q = 0.30950927734375 and same-entity conflict = 0.0 (conflicting concept: 22; λ_c = 1.0; mode entity_strict); cross-entity disjoint evidence present but ignored by Eq. 14: 2 entries
  - s∃ = q − λ_c·conflict = 0.30950927734375; LM margin m_t = 2.751; fused P(yes) = 0.965


Numbers are read from the JSON rows (scripts/analysis_instrumented.py), not typed. The traces show the image → ABox → claim score → fused-odds chain; they do not establish that the final answer is correct beyond the recorded gold label.