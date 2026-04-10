# IDS Benchmark Experiments

**Replication code for:**
> Sanober I, Mir RN. *Building Realistic IoT Intrusion Detection Datasets: From Benchmark Limitations to Design Guidelines.* Turkish Journal of Electrical Engineering and Computer Sciences (under review).

**Authors:** Ifrah Sanober · Roohie Naaz Mir  
**Institution:** Department of Computer Science and Engineering, National Institute of Technology Srinagar, India  
**ORCID:** [0000-0002-6860-2425](https://orcid.org/0000-0002-6860-2425) · [0000-0002-6460-0684](https://orcid.org/0000-0002-6460-0684)

---

## Overview

This repository contains the complete experimental pipeline used to benchmark four ML/DL models across five widely-used IDS datasets. Results from these experiments ground the empirical analysis, design guidelines, and testbed roadmap proposed in the paper.

**Models:** Random Forest · XGBoost · 1D-CNN · LSTM  
**Datasets:** NSL-KDD · UNSW-NB15 · CIC-IDS2017 · BoT-IoT · ToN-IoT

---

## Repository Structure

```
├── notebooks/
│   ├── 01_dataset_exploration.ipynb   ← Load, profile, and preprocess all datasets
│   ├── 02_ml_models.ipynb             ← Random Forest + XGBoost experiments
│   ├── 03_dl_models.ipynb             ← 1D-CNN + LSTM experiments (HPC recommended)
│   └── 04_results_analysis.ipynb      ← Aggregate results, paper figures, LaTeX table
├── results/                           ← Auto-created: metrics JSON/CSV + model files
├── figures/                           ← Auto-created: paper-ready figures + LaTeX table
├── data/                              ← Place downloaded datasets here (see below)
├── requirements.txt                   ← Python dependencies
├── LICENSE                            ← MIT License
└── README.md
```

---

## Datasets

All five datasets are publicly available and must be downloaded separately. Due to size and licensing constraints they are not included in this repository.

| Dataset | Source | Place at |
|---|---|---|
| NSL-KDD | [UNB](https://www.unb.ca/cic/datasets/nsl.html) | `data/nslkdd/` |
| UNSW-NB15 | [UNSW](https://research.unsw.edu.au/projects/unsw-nb15-dataset) | `data/unsw_nb15/` |
| CIC-IDS2017 | [UNB](https://www.unb.ca/cic/datasets/ids-2017.html) | `data/cicids2017/merged.csv` |
| BoT-IoT | [UNSW](https://research.unsw.edu.au/projects/bot-iot-dataset) | `data/botiot/` |
| ToN-IoT | [UNSW](https://research.unsw.edu.au/projects/toniot-datasets) | `data/toniot/` |

**CIC-IDS2017 note:** The dataset is distributed as separate daily CSV files. Merge them before running:

```python
import pandas as pd, glob
dfs = [pd.read_csv(f) for f in glob.glob('data/cicids2017/raw/*.csv')]
pd.concat(dfs).to_csv('data/cicids2017/merged.csv', index=False)
```

---

## Setup

```bash
git clone https://github.com/<your-username>/ids-benchmark-experiments
cd ids-benchmark-experiments
pip install -r requirements.txt
```

Python 3.10+ is recommended. For DL experiments (Notebook 03), a GPU-enabled environment or university HPC is strongly recommended.

---

## Execution Order

Run notebooks sequentially. Each saves its outputs before the next begins.

```
01 → 02 → 03 → 04
```

| Notebook | Recommended Environment | Est. Runtime |
|---|---|---|
| 01 — Dataset Exploration | Local | 15–30 min |
| 02 — ML Models | Local | 1–3 hours |
| 03 — DL Models | HPC / GPU | 4–20 hours |
| 04 — Results Analysis | Local | < 5 min |

**Running on HPC (SSH + screen):**

```bash
# Convert notebooks to scripts
jupyter nbconvert --to script notebooks/03_dl_models.ipynb

# Fix HPC-specific issues
sed -i 's/display(/print(/g' 03_dl_models.py
sed -i '/get_ipython/d' 03_dl_models.py
sed -i 's/import matplotlib.pyplot as plt/import matplotlib\nmatplotlib.use("Agg")\nimport matplotlib.pyplot as plt/' 03_dl_models.py

# Run inside a screen session
screen -S ids_dl
python 03_dl_models.py 2>&1 | tee logs/dl_run.log
```

---

## Outputs

After running all notebooks, the `figures/` directory will contain:

| File | Description |
|---|---|
| `combined_summary.csv` | Full results table (all 20 model × dataset runs) |
| `table_results.tex` | LaTeX results table for direct inclusion in paper |
| `fig_model_comparison.png` | Macro-F1 comparison across all models and datasets |
| `fig_dataset_variance.png` | Dataset-driven performance variance per model |
| `fig_accuracy_f1_gap.png` | Accuracy vs macro-F1 gap analysis |
| `fig_metric_overview.png` | Multi-metric overview per model |
| `fig_perclass_heatmap_*.png` | Per-class F1 heatmaps per dataset |

---

## Reproducibility

All random seeds are fixed (`RANDOM_STATE = 42`). Train/test splits are stratified and deterministic. Model hyperparameters are documented in each notebook. All results are saved as JSON and CSV for independent verification.

Key implementation decisions documented in the notebooks:

- **Data leakage prevention:** Label-encoding is applied after splitting; scaler is fit only on training data
- **Class imbalance handling:** Balanced class weights for RF; sample weights for XGBoost; class-weighted loss for CNN/LSTM
- **Rare class handling:** Classes with fewer than 2 samples after sampling are dropped with a warning; `classification_report` is computed over classes present in the test split only, with absent classes assigned F1=0
- **DL training:** Early stopping (patience=5), ReduceLROnPlateau, and model checkpointing are used throughout

---

## Key Results

| Model | Mean Macro-F1 | Best Dataset | Worst Dataset |
|---|---|---|---|
| XGBoost | 0.8624 | BoT-IoT (1.0000) | UNSW-NB15 (0.5065) |
| Random Forest | 0.8514 | BoT-IoT (0.9925) | UNSW-NB15 (0.4991) |
| LSTM | 0.5727 | ToN-IoT (0.7561) | UNSW-NB15 (0.3426) |
| 1D-CNN | 0.3977 | NSL-KDD (0.7259) | ToN-IoT (0.0802) |

The accuracy–macro-F1 gap exceeded 0.05 for every dataset, reaching 0.629 for the 1D-CNN on CIC-IDS2017 — the largest single discrepancy observed. See the paper for full analysis.

---

## Citation

If you use this code, please cite:

```bibtex
@article{sanober2025ids,
  title   = {Building Realistic {IoT} Intrusion Detection Datasets:
             From Benchmark Limitations to Design Guidelines},
  author  = {Sanober, Ifrah and Mir, Roohie Naaz},
  journal = {Turkish Journal of Electrical Engineering and Computer Sciences},
  year    = {2025},
  note    = {Under review}
}
```

---

## License

Code in this repository is released under the [MIT License](LICENSE). The datasets used are subject to their own respective licenses — please refer to each dataset's official page for terms of use.
