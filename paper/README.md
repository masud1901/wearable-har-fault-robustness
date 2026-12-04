# Manuscript source

The paper is `main.tex`; tables are written inline, and Figure 1 is drawn with TikZ. The five PDF figures referenced by the manuscript are in `figures/`. PNG previews support `figure_guide.md`.

## Compile

Upload this directory to Overleaf and compile `main.tex` with pdfLaTeX and BibTeX. No compiled PDF is stored here because a TeX engine was unavailable in the authoring environment. After compiling, check page count, table/figure placement, and two-column readability.

Before submission, fill the author, affiliation, and email placeholders and confirm the venue page limit. All citation keys resolve. The online-versus-issue year choices for `chen2021survey` and `kwapisz2011` remain unchanged pending author preference; source-to-claim fit still needs the authors' final review.

## Regenerate figures

From the repository root, see the commands in the top-level README. Most figures use the saved stress outputs in `results_kaggle/chain/stress/`; the signal illustration also needs UCI-HAR in `data/`.
