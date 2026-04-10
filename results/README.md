# results/

This directory is auto-created when you run the notebooks.

## Contents after running all notebooks

| File | Created by | Description |
|---|---|---|
| `summary_ml.csv` | Notebook 02 | ML model results summary |
| `summary_dl.csv` | Notebook 03 | DL model results summary |
| `combined_summary.csv` | Notebook 04 | All 20 runs combined |
| `full_metrics_ml.json` | Notebook 02 | Per-class metrics + confusion matrices (ML) |
| `full_metrics_dl.json` | Notebook 03 | Per-class metrics + confusion matrices (DL) |
| `rf_*.pkl` | Notebook 02 | Saved Random Forest models |
| `xgb_*.json` | Notebook 02 | Saved XGBoost models |
| `*.keras` | Notebook 03 | Saved CNN/LSTM model checkpoints |

## Note on model files

Saved model files (`.pkl`, `.json`, `.keras`) are excluded from version
control via `.gitignore` due to their size. Only the result summary CSVs
are tracked. To reproduce the models, re-run the notebooks.
