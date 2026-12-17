# School electricity demand analytics

Reproducibility materials for *Sensitivity of School Electricity Demand Analytics to Data Reconstruction and Operational Assumptions: Probabilistic Forecasting, Energy-Conserving Scheduling and Risk Assessment* (Sandura Shumba and Ndai Mapaso).

Intended repository: https://github.com/sanshumba/school-electricity-demand-analytics

## Setup and execution

Use Python 3.11 or 3.12 and Bash (macOS/Linux). From the repository root:

```bash
bash RUN_COMPLETE.sh --smoke
WORKERS=3 bash RUN_COMPLETE.sh
```

The full run is computationally expensive and requires substantial disk space. Restart with the same settings to resume checkpoints. The smoke command installs dependencies and preprocesses inputs; it does not run the full experiments. For the historical rescoring stage, obtain `forecasting_results.zip` separately and place it in the repository root, or set `P0_ARCHIVE` to its absolute path. This archive is intentionally excluded from this distribution. GitHub ordinary Git uploads reject files over 100 MiB; attach the archive to a GitHub Release or use Git LFS rather than ordinary Git. Download it locally before running.

## Contents

- Root Python and shell scripts: unified forecasting, reconstruction, scheduling, recovery and reporting.
- `remaining_execution/`, `Reviewer_Experiments/`: additional statistical and reviewer analyses.
- `inputs/`: supplied raw/enhanced input archive and daily exposure panel. Original public electricity dataset: https://doi.org/10.17632/nm2vc4v2br.1. The daily panel is supplied, not regenerated from national exposure records. Confirm redistribution rights for both inputs before making the repository public.
- `reference_results/`, `reviewer_reference_results/`: earlier frozen summaries retained for provenance.
- `final_frozen/`: latest frozen results, including final 21-contrast adaptive analysis and archive audit. Use these in preference to earlier summaries where they differ. These are not newly generated results.
- `verification/`: manuscript statistical verification script and reports. The script needs the final manuscript `main.tex` beside it (not included here to avoid publishing the submission manuscript prematurely), and the original `Final_Submission_Results_Update.zip` as its argument. A ZIP with the same internal layout can be reconstructed from `final_frozen/`.

## Additional audits

After the full run, the final adaptive recheck requires a ZIP of the unified outputs (including `outputs/recovery/import_municipal/`), e.g. the original `RERUN_RESULTS.zip`. The historical archive audit requires the separate historical prediction ZIP containing `outputs/depth5/P1/pooled/`.

Run the final recheck on a working copy of `final_frozen/` to avoid overwriting frozen results:

```bash
python final_frozen/archive_audit.py /path/to/forecasting_results.zip
# On a working copy only:
python final_frozen/recheck_adaptive.py /path/to/RERUN_RESULTS.zip
```

## Limitations

The combined entry point has not been independently executed end-to-end in a clean environment. It does not automatically regenerate every manuscript table or figure, and the final adaptive recheck is a separate step. Historical P1 prediction differences remain unexplained; the final manuscript uses the revised prospective results and historical P0 common-mask rescoring. Earlier README files document development-stage limitations and should not be treated as the final results specification. No software or data licence is assigned here; the authors should confirm licensing before public release.
