Build (needs a TeX distribution; or upload this folder to Overleaf):
  pdflatex main && bibtex main && pdflatex main && pdflatex main
Files: main.tex, references.bib, figures/ (PDF figures taken from the final run).
main.tex is generated from ../report.md by ../md2tex.py; edit either, but not both.
