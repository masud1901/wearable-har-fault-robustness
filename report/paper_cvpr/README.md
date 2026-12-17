# ELEC 872 project report (CVPR-style LaTeX)

This project uses the CVPR author kit as a conference-paper-style template for the
ELEC 872 project. The course instructions, not CVPR conference submission rules,
govern the report. The title is "Severity-Dependent Robustness and Prediction Shifts
in Wearable Activity Recognition Under Synthetic Sensor Faults".
The figures and
results are in `report/paper_cvpr/fig/` and `results/stress/`.

## Compile

The course requires the camera-ready, non-anonymous template. Upload this folder to
Overleaf and compile `main.tex` with pdfLaTeX + BibTeX (or use "Recompile from
scratch"). There is no local TeX installation, so the final PDF page count and layout
have not yet been checked.

The course presentation specifies a 5--6 page report, excluding references, submitted
as a PDF. Check the latest OnQ instructions for the exact page-count and submission
requirements. The code must also be submitted separately.

## Files

- `main.tex` -- CVPR 2027 entry point (loads `preamble.tex`, `cvpr.sty`, sections)
- `sec/0_abstract.tex`, `1_intro.tex`, `2_related.tex`, `3_method.tex`,
  `4_results.tex`, `5_limitations.tex`, `6_conclusion.tex` -- manuscript sections
- The model-architecture and training-settings tables are combined. The table of
  macro F1 averaged over severity levels was removed from the main paper; its
  qualitative comparison remains in the Results text.
- `fig/` -- the five figure PDFs used by the paper (`fig_signals`, `fig_curves`,
  `fig_collapse_arrows`, `fig_confidence`, `fig_recall`); the workflow figure is TikZ
  inside `sec/1_intro.tex`
- `main.bib` -- bibliography entries for the paper; citation keys retained
- `cvpr.sty`, `ieeenat_fullname.bst`, `preamble.tex` -- CVPR 2027 template files

## Source-level checks performed

- Every `\includegraphics` path exists under `fig/`.
- Every `\cite` key resolves to an entry in `main.bib`.
- Every `\ref` has a matching `\label`.
- All tables are inline in the section files; no external table files are referenced.
