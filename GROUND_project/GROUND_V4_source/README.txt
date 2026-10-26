GROUND_V4_source -- reconstructed LaTeX source of /home/tahirahmad/GROUND_project/GROUND_V4.pdf (36 pp.)
==========================================================================================================

Contents
--------
GROUND_V4.tex        single self-contained source (preamble + number macros + all 59 table blocks verbatim from
                     GROUND-Final.tex; prose, algorithms, Definition 1 and Figure 1 caption follow GROUND_V4.pdf)
GROUND_V4.bib        the 57 works cited in GROUND_V4.pdf (entries copied verbatim from GROUND_V3/paper/references.bib;
                     no entry was invented or edited)
acl_natbib_v4.bst    local copy of GROUND_V3/paper/acl_natbib.bst with ONE change (see "Citation labels" below)
figures/             the 21 fig_*.pdf files, copied from GROUND_V3/paper/latex_FINAL_GROUND_V3_FULL/figures/
verify_pages.py      page-by-page text comparison (PyMuPDF) of a compiled PDF against the original PDF
GROUND_V4.pdf        the PDF produced by the compile command below (kept for reference)

Compile
-------
    export PATH=/ceph_data/tahirahmad/GROUND_v2/envs/tex/bin:$PATH
    cd /home/tahirahmad/GROUND_project/GROUND_V4_source
    tectonic -X compile GROUND_V4.tex          # tectonic runs the bibtex/latex passes itself; result: GROUND_V4.pdf, 36 pages

Verify
------
    python3 verify_pages.py GROUND_V4.pdf ../GROUND_V4.pdf

How the source was reconstructed
--------------------------------
* Base: GROUND-Final.tex (lines 1-3223 = preamble, all number-macro blocks, \title) kept verbatim, plus
  \date{October 23, 2026} (the PDF prints that date; no author line, as in the PDF).
* Every "%%% begin <path> ... %%% end" table block, every figure environment, every equation and every
  caption/label of the base is included verbatim and unchanged (numbers were NOT corrected).  Only the
  positions of two figure environments were moved earlier in the source (Fig. 9 fig_M_ontocontrol.pdf and
  Fig. 10 fig_v1_name_intervention.pdf) so that LaTeX places them on the same pages as in GROUND_V4.pdf.
* The prose of Abstract, Sections 1-3, 4 (intro), 4.1-4.2.4, 4.4, 4.5, 4.6 (intro, 4.6.1-4.6.5), 4.7.1,
  4.16-4.17, 5 (Ethical Statement), 6 (Discussion) and 8 (Conclusion) was retyped from GROUND_V4.pdf
  (page text in scratch file v4pdf.txt), keeping the base's math, \cite keys, \cref/\label and macros.
  Sections 4.2.5-4.2.6 are the paragraphs of GROUND_V3/paper/latex_FINAL_GROUND_V3_FULL/main.tex (lines 3556,
  3559), Section 4.3 is the full prompt transcript that GROUND-Final.tex keeps inside \iffalse ... \fi
  (line 4380), Sections 4.6.6-4.6.7, 4.7, 4.8-4.15 and 7 (Limitations = the FIRST Limitations block of the
  base, 6262-6273) are verbatim from GROUND-Final.tex.  The base's second Limitations section is not in the PDF
  and was dropped; the PDF's section order is 5 Ethical Statement, 6 Discussion, 7 Limitations, 8 Conclusion.
* The PDF contains the literal text "agraph{...}" where its source had lost the "\par" of "\paragraph"
  (Related Work, 4 "Central finding", 4.1.3 PartialMix/Bool-V3/Lexical counterfactual, 4.14.1 three
  paragraphs, 4.16 "Attribution boundary").  These are reproduced literally as agraph{...} so that the text
  is identical; the Limitations \paragraph headings, which the PDF renders correctly (bold), are real \paragraph.
* Algorithms: the PDF's three algorithms differ from GROUND-Final.tex (they are the V3-FULL versions with new
  comments); they were retyped to match the PDF.  Algorithm 1 and 3 are full-width (algorithm*), Algorithm 2 is
  a single-column algorithm, as in the PDF.  Definition 1 (Exact supervaluation) was added (\label{def:val},
  referenced in 4.11); extra labels sec:fmethod (Section 3) and sec:theory (Section 3.7) resolve the PDF's
  "section 3" / "section 3.7" references.  Figure 1 = fig_v3_method.pdf at width 0.91\textwidth with the PDF's
  caption; a \vspace{-3pt}/\vspace{-5pt} pair reproduces the PDF's float height (measured from the PDF).
* YES/NO/UNKNOWN/REJECTED/ERROR/OK/PARTIAL are \textsc{} in Section 3 (the PDF prints them as small caps
  there) and plain upper-case elsewhere, as in the PDF.
* The single "??" of the PDF (4.5.6, "By ??, every supported acquisition order ...") was a \cref to a theorem
  label that does not exist in the base.  As requested it now resolves to the answer-preservation property,
  Eq. (6): the sentence reads "By eq. (6), every supported acquisition order preserves the full-evidence
  answer."  This is the only intentional wording difference.
* XeTeX/tectonic specifics (guarded, harmless under pdfTeX): \ifdefined\XeTeXversion ... \fi maps the one
  literal U+00D7 ("eta×1" in a verbatim table row) to $\times$; \providecommand{\href}[2]{#2} and
  \usepackage{url}\urlstyle{same} are needed because the ACL .bst emits \href/\url (the PDF prints the URL in
  the text font, with no links).

Citation labels and bibliography
--------------------------------
* The PDF uses textual author-year citations everywhere (natbib \cite in authoryear mode), and ALWAYS prints
  "First-author et al. (year)" for works with two or more authors (e.g. "Bruns et al. (2000)",
  "Gupta et al. (2023)", "de Moura et al. (2008)").  acl_natbib_v4.bst therefore changes only
  FUNCTION {format.lab.names} so that >=2 authors give "et al."; the reference-list formatting is the
  unchanged ACL style, which matches the PDF's list entry for entry.
* One citation in the PDF, "Tseitin et al. (1983)", has a single-author entry; it is written as
  \citeauthor{tseitin1983} et al.\ (\citeyear{tseitin1983}) so that the text matches while the entry stays a
  real citation.
* Nine works appear in the PDF's reference list without being cited in its text (Chen 2024, Gurari 2018,
  Liu 2024, Liu 2025, McKenzie 2023, Menon & Vondrick 2023, Pratt 2023, Sarkar 2025, Sun 2024); they are
  included with \nocite.  Rendered list: 57 entries, same works and order as the PDF (the "78 entries"
  in the task statement is not what the PDF contains; it has 57).  For 22 works the task statement pointed to
  novelty_refs.bib, but the PDF's list wording ("In Proceedings of the IEEE Conference on Computer Vision
  and Pattern Recognition, pages 39-48." etc.) is that of the GROUND_V3/paper/references.bib entries
  (andreas2016nmn, gupta2023visprog, lin2014coco, kleene1952, vanfraassen1966, ...), so those keys are cited
  instead; bai2025qwen25vl ("Shuai Bai et al.") is used for both Qwen2.5-VL citations, as the PDF has one entry.

Verification result (tectonic build, 2026-10-26)
------------------------------------------------
    pages: compiled 36, original 36
    identical pages (line-break/hyphenation-insensitive): 6/36 (pages 15, 16, 18, 21, 23, 30 - the float-only
    pages); mean page similarity 0.905; every table, figure and algorithm float is on the same page and in
    the same position (top/bottom, column) as in the original on all 36 pages; all 60 tables, 21 figures,
    3 algorithms, 9 equations and the 57 references render; no undefined references.
    Whole-document comparison (all pages concatenated, line breaks ignored): the only token-level
    differences are
      (a) accented names that the original PDF's text layer lost (it prints "Suris", "Unluyurt", "Bjrner",
          "Dollar", "Krotzsch", "Simancik", "Dumanci c", "Naher"; this build prints Surís, Ünlüyurt, Bjørner,
          Dollár, Krötzsch, Simančík, Dumančić, Näher from the unchanged .bib entries);
      (b) "By eq. (6)," instead of "By ??," (intentional, see above);
      (c) text-extraction order inside Eq. (1), (5), (6) (large delimiters/operators are emitted in a
          different order by pdfTeX and XeTeX; the typeset formulas are the same).
    Remaining page differences are line-break drift: the original was typeset by pdfTeX with microtype font
    expansion (its glyph ToUnicode maps and expansion-dependent line breaks show this); tectonic/XeTeX
    cannot expand fonts, so a few paragraphs take one line more, which accumulates to about one line per text
    page (max. ~25 lines, i.e. half a column, around pages 31-33) and moves the first/last lines of text
    pages across page or column boundaries.  Compiling the same source with pdflatex should remove most of
    this drift; pdflatex is not installed on this machine.
