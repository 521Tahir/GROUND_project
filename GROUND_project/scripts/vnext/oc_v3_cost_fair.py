"""GROUND V3 cost, FAIR in-context baseline (after the final internal review found the B1-c timing in oc_v3_cost.py uncached).
Same process, same images (20 V2 DEV), same questions for both pipelines (identical seeded samplers), GPU-synchronised wall clock:
  GROUND-ONTO V3 two-source pipeline exactly as in oc_v3_cost.py (W1-W4);
  B1-c-cached: ONE cached image prefill per image (the same KV-prefix mechanism GROUND uses for its leaf queries) + one suffix forward per question,
  and, for repeated workloads (W3, W4), memoisation of identical (image, prompt) pairs so an unchanged definition is never re-asked.
Everything else (models, prompts, edit stream) is reused from oc_v3_cost.py by executing its preamble. Output: ontocontrol/v3/COST_V3_FAIR.json."""
import os, json, time, random
HERE = os.path.dirname(os.path.abspath(__file__)); src = open(f"{HERE}/oc_v3_cost.py").read()
exec(src[:src.index('R = {k: [] for k in')])
R = {k: [] for k in ("W1_onto_full", "W2_onto_full", "W3_onto_full", "W4_onto_full", "W1_b1c_cached", "W2_b1c_cached", "W3_b1c_cached", "W4_b1c_cached_memo", "W4_b1c_asks")}
NAMES = ("o1", "o2", "wn", "oi", "lex")
for i in IMGS:
    sampler = lambda tag: random.Random(f"fair|{i}|{tag}")
    r1 = sampler("w1"); qs = r1.sample(sorted(ONTOS["o1"]), 10); q1 = qs[:1]
    dt, _ = timed(lambda: answer_requests(Session(i, True), COMPS["o1"], TBOX["o1"], q1)); R["W1_onto_full"].append(dt)
    dt, _ = timed(lambda: answer_requests(Session(i, True), COMPS["o1"], TBOX["o1"], qs)); R["W2_onto_full"].append(dt)
    def w3g():
        s = Session(i, True); r = sampler("w3")
        for n in NAMES: answer_requests(s, COMPS[n], TBOX[n], r.sample(sorted(ONTOS[n]), 10))
    dt, _ = timed(w3g); R["W3_onto_full"].append(dt)
    def w4g():
        s = Session(i, True); C = Compiler(tb(EDITS[0]), LEAVES); prev = tb(EDITS[0]); r = sampler("w4")
        for k in range(31):
            cur = tb(EDITS[k])
            if k:
                for name in sorted(set(prev) | set(cur)):
                    if prev.get(name) != cur.get(name): C.apply({"op": "delete", "concept": name} if name not in cur else {"op": "set", "concept": name, "definition": cur[name]})
            qq = [q for q in r.sample(sorted(cur), min(10, len(cur))) if C.R[q].status != "rejected"]; answer_requests(s, C, cur, qq); prev = cur
    dt, _ = timed(w4g); R["W4_onto_full"].append(dt)
    # ---- B1-c with a cached image prefill (and memoisation for repeated prompts) ----
    def b1c_cached(prompts, memo=None):
        st = prefill(load_img(i)); n = 0
        for p in prompts:
            if memo is not None and p in memo: continue
            v = ask(st, p, kind="mllm_question"); n += 1
            if memo is not None: memo[p] = v
        return n
    dt, _ = timed(lambda: b1c_cached([B1C(ONTOS["o1"], q1[0])])); R["W1_b1c_cached"].append(dt)
    dt, _ = timed(lambda: b1c_cached([B1C(ONTOS["o1"], q) for q in qs])); R["W2_b1c_cached"].append(dt)
    def w3b():
        r = sampler("w3"); return b1c_cached([B1C(ONTOS[n], q) for n in NAMES for q in r.sample(sorted(ONTOS[n]), 10)], memo={})
    dt, _ = timed(w3b); R["W3_b1c_cached"].append(dt)
    def w4b():
        r = sampler("w4"); prompts = []
        for k in range(31):
            cur = EDITS[k]
            for q in r.sample(sorted(cur), min(10, len(cur))):
                prompts.append(f'In this task, "{q}" means any of the following and nothing else: {", ".join(cur[q]["members"])}. Is there a "{q}" in the image? Answer yes or no.')
        return b1c_cached(prompts, memo={})
    dt, n_ = timed(w4b); R["W4_b1c_cached_memo"].append(dt); R["W4_b1c_asks"].append(n_)
    print(i, {k: round(v[-1], 3) for k, v in R.items() if v}, flush=True)
summ = {k: {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "mean": float(np.mean(v)), "n": len(v)} for k, v in R.items() if v}
OUT = {"images": len(IMGS), "caveat": "shared card (another user's job); both pipelines measured in the same process, interleaved per image",
       "note": "W4 for GROUND samples questions from the incrementally compiled ontology and skips rejected concepts; B1-c asks the same sampler's questions with member lists",
       "summary_seconds": summ, "raw": R}
json.dump(OUT, open(f"{O}/v3/COST_V3_FAIR" + ("_smoke" if os.environ.get("OC_SMOKE") else "") + ".json", "w"), indent=1); print(json.dumps(summ, indent=1))
