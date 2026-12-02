# CCECE 2027 paper source (Overleaf)

This folder is intentionally kept untracked by Git (`/report/` is in `.gitignore`). Upload its
contents to a new Overleaf project and compile `main.tex` with pdfLaTeX; IEEEtran is available in
Overleaf by default.

## Files

- `main.tex` -- 6-page IEEE conference paper, Track 3 (Communications, Networking, and Signal Processing)
- `references.bib` -- cited references only
- `figures/placements.png` -- Kalman placement schematic
- `figures/severe_comparison.{pdf,png}` -- severe-level accuracy comparison

## Before compiling

1. Replace `[Co-author]`, the two `[Affiliation]` fields, and the two `[Email]` fields in the
   `\author` block of `main.tex`.
2. Compile with pdfLaTeX. If a bibliography is not produced, run BibTeX on `main` and recompile
   twice, or use Overleaf's "Recompile from scratch".
3. Check that the PDF is at most 6 pages. Pages 7--8 incur extra charges. The manuscript was
   written to fit 6 pages; minor author-detail changes should not affect length.

## Submission details

- Conference: 40th IEEE Canadian Conference on Electrical and Computer Engineering (CCECE 2027), Toronto, May 2027.
- Track: 3 -- Communications, Networking, and Signal Processing.
- Submission system: Sparcly, https://conferences.sparcly.ai/SP/CCECE2027
- Full-paper deadline: **25 January 2027**
- Decision: **25 March 2027**
- Camera-ready: **15 April 2027**
- Format: IEEE conference format (two columns), English, original work, PDF upload.
- Accepted papers are published in the CCECE 2027 Proceedings and submitted for IEEE Xplore.

## Scope note

The paper reports three completed datasets: UCI-HAR, MotionSense, and WISDM. PAMAP2 is explicitly
listed as future work in the limitations. Do not reintroduce four-dataset claims into the text
unless that experiment is actually completed and the numbers are updated from new result files.

## Source-level checks already done

- All figure paths referenced in `main.tex` exist.
- All `\cite{}` keys resolve to entries in `references.bib`.
- No local TeX installation or PDF was produced; page-fit tuning is expected in Overleaf.
