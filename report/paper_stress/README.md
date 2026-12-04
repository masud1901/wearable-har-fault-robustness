# Stress-test paper (draft, 2026-12-02)

"Which sensor faults matter?" Exploratory results of the second stress-test run. The earlier paper
(`report/paper/`) is a separate study and is unchanged.

All tables are typed inside `main.tex`; there is no separate tables folder.

Rebuild figures and tables from the results (needs `results_kaggle/chain/stress/`):

    python3 -m analysis.stress_summary
    python3 -m analysis.stress_figures        # confidence, per-activity recall and collapse-arrow figures
    python3 -m analysis.fig_workflow          # illustrated workflow figure (not used by main.tex); needs the WISDM data
    python3 -m analysis.fig_stress_signals    # signal figure; needs the UCI-HAR data (KALMANHAR_DATA)

Compile on Overleaf: upload this folder and build `main.tex` with pdfLaTeX. It has **not been compiled**, so the
page count is unknown.

Before submitting:
- fill in co-author, affiliations and emails;
- check the page limit;
- read the cited related work; only titles, authors and abstracts or venue details were checked for the new entries,
  and the other entries were copied from `report/paper/references.bib`;
- decide with the instructor whether this or the earlier paper is the submission.

`report/` is in `.gitignore`: add new files here with `git add -f`.
