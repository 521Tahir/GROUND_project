# ARR / NAACL submission-format check (fetched 2026-10-08 from https://aclrollingreview.org/cfp)

Requirements (quoted from the ARR CFP page):
- Long papers: "up to eight (8) pages of content" plus unlimited references; short papers four pages.
- Limitations section is mandatory, "will not count toward the page limit" and must appear "at the end of the paper, before the references"; its absence is grounds for desk rejection.
- Optional "Ethical considerations" section after the conclusions (not counted); the Responsible NLP checklist is mandatory and reviewed; incorrect answers can cause desk rejection.
- Anonymity: no author names/affiliations; self-citations in the third person; no non-anonymised supplementary material; no tracking links.
- References after the main text; "Appendices should come after the references" and "do not count towards the page limit"; appendices in double-column ACLPUB format.
- Official ACL style template is required; non-compliant formatting is rejected without review.
- No specific upcoming cycle deadline is listed on the page (policy changes effective October 2026 are referenced); a NAACL-specific call was not retrieved — check the venue's own CFP for its ARR commitment deadline.

Consequences for this manuscript (currently 20 pages in IEEE Access format, no LaTeX source on disk):
1. Convert to the ACL template (acl.sty, anonymous mode); the 8-page budget must hold §1–§6 with: problem/definitions (§III-A/B compressed), the deployed method (ABox, router, S-CRD, binary fusion; geometry compilation in one paragraph with the fidelity numbers), Tables 2/3 (compressed), Table 13 (paired CIs), the E2 matched-control table, E3 and E4 as one "mechanism" table, and the coverage/consistency results (Tables 5/7 merged). Everything else (Tables 1, 6, 8–12, 14, runtime, theory, audits, sweeps, E5–E9 detail) goes to appendices after the references.
2. Mandatory Limitations section before references: use manuscript/RESULTS_TEXT_DRAFT.md §Limitations (10 items).
3. Ethical considerations: keep the existing statement, move after conclusions.
4. Responsible NLP checklist answers must reflect: no human-subject data collected; no human annotation performed (packets prepared); benchmark licenses; compute reporting (Table XI-b, E11b); seeds and statistics (Table 13); model and ontology release plan (local anonymised package).
5. Do not meet the page budget by shrinking fonts or figures; move content to appendices instead.
