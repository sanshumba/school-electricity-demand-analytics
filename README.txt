UNIFIED RERUN — integration candidate, not a certified replication
On macOS with Python 3.11 or 3.12, open Terminal in this folder and run:
  bash START.sh --smoke
Then, if successful:
  bash START.sh
Default 3 workers; override with WORKERS=2 bash START.sh. Restart the same command to resume atomic forecast and operational checkpoints. Do not edit source or configuration mid-run. Delete outputs and data for a fresh run. Allow substantial disk space and multiple days. Send RERUN_RESULTS.zip after completion.
Inputs: supplied raw/enhanced archive and supplied daily exposure/cost panel. The latter is not reconstructed from original national load-shedding records. No prior predictions included.
Limitations: integration candidate only; full run and end-to-end smoke not executed here. P0 matched training window is provisionally 28 days shorter; historical calibration and fixed independent fits are not fully replicated. Four tariff scenarios use interval-specific recovery costs; simplified calendar is explicitly a new counterfactual (weekday 08–09 peak, 09–15 standard, otherwise off-peak). Public holidays follow weekday. This does not reproduce the historical final-window recovery-price scenario. Additional adjusted adaptive/tie-breaking inference and exact manuscript table/figure mapping remain incomplete. Generic LaTeX tables are generated, not a finished manuscript. Fit counts are completed-checkpoint implied counts, not counts of interrupted fits. Do not use this package to claim full reproducibility.
