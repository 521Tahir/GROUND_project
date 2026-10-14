# V3 submission compliance (verified 2026-10-14 from the official pages)

## Venue eligibility
- **NAACL 2027** (https://2027.naacl.org/calls/main_conference_papers/, fetched 2026-10-14):
  - ARR submission deadline: **12 October 2026**.
  - Meta-reviews: 18 December 2026.
  - Commitment: 23 December 2026.
  - Notification: 10 February 2027.
  - Conference: 1–5 June 2027.
- **ARR dates** (https://aclrollingreview.org/dates): EACL 2027 used the 3 August 2026 cycle; NAACL 2027 and COLING 2027 use 12 October 2026; ACL 2027 uses the "January 2027" cycle (exact day not yet published).
- **Status of this paper.** This session has no record of an ARR submission of GROUND V2 to the October 2026 cycle, and it cannot verify one: the ARR/OpenReview account is the authors'.
  - **If it was submitted to the October cycle:** NAACL 2027 commitment is possible on 23 December with those reviews. V3 would then be a *resubmission* to a later cycle, not a replacement during review.
  - **If it was not submitted:** NAACL 2027 is closed. The next valid route is the **January 2027 ARR cycle** (ACL 2027), or a later cycle. The scientific revision is unaffected.
  - **Decision needed from the authors:** which of the two applies.
- **Resubmission rule** (ARR CFP): a resubmission must link to the previous submission, and papers whose prior meta-review score is 1.5 cannot be resubmitted under some conditions. Check this against the actual ARR record.

## Format (ARR CFP, fetched 2026-10-14)
| Rule | Requirement | V3 build |
|---|---|---|
| Template | official ACL style (`acl.sty`, review mode) | `GROUND_V3/paper/main.tex` uses `\usepackage[review]{acl}` with the unmodified `acl.sty` |
| Length | long paper: ≤ 8 pages of content | checked by `build_v3.sh` (the Conclusion must end by page 8; checked on the rendered PDF) |
| After the content | unlimited: Limitations (required), Ethical considerations (optional), references | present |
| Limitations | required; desk rejection if missing; no new results in it | present; no results |
| Appendices | allowed, **double-column format**; reviewers are not required to read them; the paper must be self-contained | double-column; the main text is self-contained |
| Abuses | no extra results in Limitations, related work not exclusively in the appendix, no vertical-space hacking | checked |
| Anonymity | no author names or affiliations; self-citations in the third person; no links to non-anonymised resources | `Anonymous ACL submission`; no URLs to personal resources |
| Artifact links | only anonymised (e.g. Anonymous GitHub); no Google Drive or Dropbox | **no link included**: no anonymous repository exists yet, and creating one needs the authors' account |
| Responsible NLP checklist | mandatory | draft answers in `GROUND_V3/paper/RESPONSIBLE_NLP_CHECKLIST.md`, to be confirmed by the authors |

## Final checks (filled by the build script; see `GROUND_V3/paper/BUILD_REPORT.json`)
- main-content page count;
- unresolved references;
- TBD cells;
- placeholder or draft text;
- identity strings;
- figure and table legibility, by visual inspection of rendered pages.
