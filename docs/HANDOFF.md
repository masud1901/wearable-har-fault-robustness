# Handoff: continuing on another computer (written 2026-12-02)

## Get the code
```
git clone https://github.com/masud1901/wearable-har-fault-robustness.git      # private repository
cd wearable-har-fault-robustness
git checkout heldout-corruption                                        # all recent work; not merged into main
pip install -r requirements.txt                                        # plus: pandas scikit-learn pytest
```

## Where the project stands
**Current framing (2026-12-02): `docs/research_statement.md`** (which faults matter, where classifiers collapse,
class bias, unfiltered signals). Not yet confirmed with the instructor.

Direction since 2026-12-01 (exploratory): how much stress can a deep sensor classifier take, where does it
break, and can a score warn without labels? Main model: standard 1D ResNet; the small CNN is the comparison.

Latest run, `kalman-har-breakdown` (code `experiments/run_breakdown.py`, `kalmanhar/warn.py`,
`analysis/analyze_breakdown.py`):
- finished UCI-HAR (5 seeds), MotionSense (3), WISDM (3), PAMAP2 (1 seed only); cut at Kaggle's 12 h limit;
- breakdown points and AUROC are usable;
- **alarm rates and lead times are not**: alarms fire on 34-100% of clean batches (target 5%), because thresholds
  come from random validation batches instead of per-subject ones.

Done in code on 2026-12-02, not yet run on real data: per-subject alarm calibration, training-embedding Frechet
reference, model checkpoints (`docs/predictions_breakdown.md` Sec. 7). Still open: the disagreement threshold uses
clean test windows (validation subjects differ between seeds).

**Second stress-test run (2026-12-02):** notebooks `kaggle/stress_gpu` and `kaggle/stress_rf`
(`kalman-har-stress-gpu`, `kalman-har-stress-rf`); see `docs/predictions_breakdown.md` Sec. 8. Uses the same inputs as the
first run (not unfiltered). To merge: copy the files of both outputs' `results_stress/<dataset>/` folders into one
tree (names do not collide), then `python3 -m analysis.analyze_breakdown --results-dir <tree>`.

**Results (collected 2026-12-02):** all 47 jobs finished; in `results_kaggle/chain/stress/` (results added to git, checkpoints not;
forest models remain on Kaggle). Summary: `docs/research_statement.md` Sec. 7.5 and 7.6 (`analysis/why_class.py`).
About 2.2 GPU hours were left until Saturday Dec 5.

**New paper draft (2026-12-02):** `report/paper_stress/` (stress-test results; the earlier paper in `report/paper/`
is unchanged). Numbers, tables and figures: `python3 -m analysis.stress_summary`. Not yet compiled.
Upload `report/paper_stress/` to Overleaf. Open points:
- 2026-12-03: the main measure in `report/paper_stress/` is now per-subject macro F1 (collapse = 10-point F1 drop), not accuracy.
  `docs/research_statement.md` numbers are still accuracy based.
- Tables are typed inside `main.tex`. `analysis.stress_summary` writes copies to `results_kaggle/chain/stress/summary/latex/`; copy changes into `main.tex` by hand.
- 2026-12-03: Table III (fault alone) was wrong (it averaged each run's top class) and is corrected; abstract and
  TikZ workflow figure revised. The figure has not been rendered; check it on first compile.
- An illustrated alternative is in `figures/fig_workflow.pdf` (`analysis/fig_workflow.py`), not used by `main.tex`.
- Checkpoints (`*.pt`) are not in git; they are in the Kaggle outputs (copy in `results_kaggle/chain/stress/checkpoints/`).

Next steps:
1. Alarm rates are still above target; find out why the deep models are weak on PAMAP2.
2. Check with Dr. Azadeh that the research statement fits the ELEC872 rubric (report due Dec 15).
3. Confirm what "raw" means; add unfiltered WISDM and PAMAP2 loaders and apply faults before normalisation.
4. Add the class-bias summary (collapse ranking, favoured classes per seed) to `analysis/`; vary frequency content.
5. Later: Raman dusty versus clean check; focal and triplet loss comparison; warning scores.
6. CCECE paper (due 25 Jan 2027) is drafted: co-author, affiliations and emails still blank, never compiled here.
   The page limit is unclear: this file said 8, `report/paper/README.md` says 6 (extra pages charged). Check it.

Documents: `docs/research_statement.md`, `docs/predictions_breakdown.md` (exploratory expectations), `docs/literature_breakdown.md`,
`docs/predictions_raman.md` and `_notes.md`, `docs/predictions_pamap2_handedness.md` (frozen; git tags
`predictions-frozen`, `predictions-handedness`).

## Running experiments (Kaggle only; no local training)
- Install the CLI and put a **new** API token in `~/.kaggle/access_token` (Kaggle: Settings, API). Revoke old tokens.
- Code reaches notebooks through the private dataset `masud1901/kalman-har-code-bundle`, because the GitHub
  repository is private. After new commits: `git bundle create repo.bundle heldout-corruption`, upload with
  `kaggle datasets version`, set `COMMIT` in the notebook to the full hash, then `kaggle kernels push -p kaggle/<name>`.
- Raman data cache: private dataset `masud1901/mlrod-cache`.
- Notebooks stop at 12 hours; split long runs.

## Paper and results (added to git on 2026-12-02)
- `report/paper/main.tex` : the CCECE paper (figures and bibliography alongside); earlier drafts in
  `report/paper_v1_backup/`. Upload `report/paper/` to Overleaf to compile.
- `results_kaggle/` : CSVs, JSON, prediction arrays, figures and logs of every Kaggle run. Main places:
  - `uci_har/`, `motionsense_wisdm/` : original study (commit e090241); `chain/pamap2/` its PAMAP2 run;
  - `chain/e1_uci`, `e2_ms_wisdm`, `e3_pamap2`, `rts_fix`, `combo` : extended grid, held out and combination runs;
  - `v2/` : the merged set the paper uses (`python3 scripts/merge_v2.py`, then `run_all.py --stage analysis`);
  - `chain/handedness`, `chain/raman`, `chain/raman_r10` : real fault tests;
  - `chain/breakdown/results_breakdown/` : latest stress test; its figures and tables are in `analysis/`.
- `report/` and `results_*/` are still listed in `.gitignore`: changes to tracked files show up as usual, but
  **new** files there need `git add -f`.

## Not in git
- `data/` : datasets (on the original computer it is a link to another folder). The wearable ones download with
  `scripts/download_data.py --dest data`. MLROD CSVs needed a manual browser download (CAPTCHA); the processed
  cache is the Kaggle dataset above.
- Older local runs `results/`, `results_colab/`, `results_local/`, `results_quick/` (superseded).
