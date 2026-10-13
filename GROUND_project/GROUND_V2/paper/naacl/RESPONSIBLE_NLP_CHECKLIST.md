# Responsible NLP checklist — answers for the GROUND V2 submission (to be transferred to the ARR form)

**A. For every submission**
- A1. *Did you describe the limitations of your work?* **Yes.** See the section "Limitations", which follows the conclusion.
- A2. *Did you discuss any potential risks of your work?* **Yes.** See "Ethical Considerations": harmful user definitions are followed exactly, so the ontologies themselves need policy review, and no category over attributes of people was built.
- A3. *Do the abstract and introduction summarize the paper's main claims?* **Yes.** The introduction also lists what is *not* claimed.

**B. Did you use or create scientific artifacts?** **Yes.**
- B1. *Cite the creators.* COCO, LVIS, Open Images (hierarchy only), the Google Product Taxonomy, WordNet, Qwen2.5-VL, Qwen2.5, OWLv2, LLaVA-1.5 and InternVL2.5 are all cited.
- B2. *License or terms.*
  - COCO and LVIS: CC BY 4.0 annotations; the images are under their Flickr terms.
  - Open Images hierarchy: CC BY 4.0.
  - Google Product Taxonomy: a publicly distributed file, used unmodified.
  - Models: used under their released licences.
- B3. *Use consistent with intended use?* **Yes.** The data and models are used for research evaluation only. The artifact we release (code, ontologies, questions and cached evidence) is for research.
- B4. *Personal or offensive content?* COCO contains people in images. No person-level attributes are modelled, "person" is excluded from the Retail mapping, and no personal data were collected.
- B5. *Documentation of artifacts.* The benchmarks section and the artifact README document domains, languages (English category names) and construction.
- B6. *Statistics of data splits.* **Yes.** Images, questions, categories and ontologies are given per split. Independent and non-independent units are distinguished.

**C. Did you run computational experiments?** **Yes.**
- C1. *Parameters, compute and infrastructure.* Model sizes (7B and 32B in 4-bit NF4), two 48 GB A6000 GPUs shared with other users, and measured wall-clock costs per workload (Computational Efficiency section).
- C2. *Experimental setup and hyperparameters.*
  - Every band, threshold, policy and calibrator is chosen on DEV.
  - The search grids are stated.
  - Decoding is greedy.
  - Token budgets are given.
- C3. *Descriptive statistics.*
  - 95% intervals from an image-clustered bootstrap and an image × category bootstrap.
  - McNemar tests and Holm correction for the pre-registered family.
  - TOST with a margin stated in advance.
  - Historical post-hoc analyses are labelled as such.
- C4. *Existing packages.* PyTorch, transformers, bitsandbytes, numpy and matplotlib, with versions recorded in the run manifests.

**D. Did you use human annotators or research with human subjects?** **No.**
- All gold labels are the datasets' own annotations.
- A user study with user-authored ontologies was *not* conducted. It is listed as a limitation and marked BLOCKED in the tracker.

**E. Did you use AI assistants in research or writing?** **Yes.** An AI coding assistant was used for code and drafting under the authors' direction. All numbers are generated from program outputs by scripts. *(The authors must confirm this answer before submission.)*
