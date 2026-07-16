# IDS Benchmark Experiments

**Replication code for:**
> Sanober I, Mir RN. *Building Realistic IoT Intrusion Detection Datasets: From Benchmark Limitations to Design Guidelines.* (Under review.)

**Authors:** Ifrah Sanober · Roohie Naaz Mir  
**Institution:** Department of Computer Science and Engineering, National Institute of Technology Srinagar, India  
**ORCID:** [0000-0002-6860-2425](https://orcid.org/0000-0002-6860-2425) · [0000-0002-6460-0684](https://orcid.org/0000-0002-6460-0684)

---

## Overview

This repository contains the complete experimental pipeline used to benchmark four ML/DL models across five widely-used IDS datasets, together with the scripts supporting the pilot dataset construction and data-split robustness analysis. Results from these experiments ground the empirical analysis, quantitative design guidelines, testbed roadmap, and pilot dataset validation presented in the paper.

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
├── 02b_variance.py                    ← Multi-seed variance for RF & XGBoost (5 splits)
├── deduplicate.py                     ← Per-class duplicate detection & removal
├── pilot_evaluation.py                ← Leakage audit + RF/XGBoost on pilot dataset
├── results/                           ← Auto-created: metrics JSON/CSV + variance results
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
git clone https://github.com/ifrahnaqash/ids-benchmark-experiments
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

## Pilot Dataset & Robustness Scripts

These standalone scripts support the data-split robustness analysis (Section III) and the pilot dataset construction and validation (Section VI) described in the paper. They run after the notebooks and reuse the same preprocessing conventions.

| Script | Purpose | Paper Reference |
|---|---|---|
| `02b_variance.py` | Re-evaluates RF and XGBoost across five independent stratified splits and reports mean ± std macro-F1, confirming results are stable rather than artefacts of a single partition | §III (Robustness), Table 7 |
| `deduplicate.py` | Detects and removes exact-duplicate flows per class from the raw pilot capture; reports per-class duplication rates | §VI.B, Table 4 |
| `pilot_evaluation.py` | Performs the two-part leakage audit (identifier exclusion + single-feature discriminative test) and evaluates RF/XGBoost on the deduplicated pilot dataset with repeated-seed variance | §VI.D–E, Tables 5–6 |

**Usage:**

```bash
# Multi-seed variance on the benchmark datasets (expects processed/*.npz from notebook 01)
python 02b_variance.py --seeds 5

# Deduplicate the raw pilot capture
python deduplicate.py --input pilot_dataset.csv --output pilot_dataset_dedup.csv

# Leakage audit + model evaluation on the deduplicated pilot dataset
python pilot_evaluation.py --input pilot_dataset_final.csv --output pilot_results/
```

**Note on the pilot dataset:** The pilot dataset itself is not included in this repository. It will be released publicly following completion of the full dataset-construction effort, subject to anonymisation of host-level identifiers. The scripts above document the exact processing and evaluation pipeline applied to it.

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

Running `02b_variance.py` additionally writes `results/variance_ml.csv` and `results/variance_ml.json` (per-seed and aggregated macro-F1 for RF and XGBoost).

---

## Reproducibility

All random seeds are fixed (`RANDOM_STATE = 42`). Train/test splits are stratified and deterministic. The robustness analysis (`02b_variance.py`) uses a fixed seed list (`[42, 7, 123, 2024, 999]`). Model hyperparameters are documented in each notebook and script. All results are saved as JSON and CSV for independent verification.

Key implementation decisions documented in the notebooks and scripts:

- **Data leakage prevention:** Identifier fields (IP, MAC, port, flow ID) and label-derived columns are excluded prior to training; the scaler is fit only on training data
- **Class imbalance handling:** Balanced class weights for RF; sample weights for XGBoost; class-weighted loss for CNN/LSTM
- **Rare class handling:** `classification_report` is computed over classes present in the test split only, with absent classes assigned F1=0
- **Deduplication:** Exact-duplicate flow vectors are removed per class before pilot-dataset evaluation, since volume-based attacks (and repetitive IoT telemetry) produce large numbers of identical flows that would otherwise inflate apparent sample diversity and contaminate train/test splits
- **DL training:** Early stopping (patience=5), ReduceLROnPlateau, and model checkpointing are used throughout

---

## Key Results

### Benchmark study (single-split, all four models)

| Model | Mean Macro-F1 | Best Dataset | Worst Dataset |
|---|---|---|---|
| XGBoost | 0.8624 | BoT-IoT (1.0000) | UNSW-NB15 (0.5065) |
| Random Forest | 0.8514 | BoT-IoT (0.9925) | UNSW-NB15 (0.4991) |
| LSTM | 0.5727 | ToN-IoT (0.7561) | UNSW-NB15 (0.3426) |
| 1D-CNN | 0.3977 | NSL-KDD (0.7259) | ToN-IoT (0.0802) |

The accuracy–macro-F1 gap exceeded 0.05 for every dataset, reaching 0.629 for the 1D-CNN on CIC-IDS2017 — the largest single discrepancy observed.

### Robustness (macro-F1, mean ± std over 5 splits)

| Dataset | Random Forest | XGBoost |
|---|---|---|
| NSL-KDD | 0.900 ± 0.015 | 0.935 ± 0.008 |
| UNSW-NB15 | 0.576 ± 0.004 | 0.585 ± 0.006 |
| CIC-IDS2017 | 0.864 ± 0.024 | 0.902 ± 0.012 |
| BoT-IoT | 0.994 ± 0.006 | 0.999 ± 0.001 |
| ToN-IoT | 0.968 ± 0.001 | 0.965 ± 0.002 |

All per-cell standard deviations are below 0.025, confirming stability across splits. The across-dataset spread is an order of magnitude larger, confirming that dataset choice — not partition choice — is the dominant source of evaluation variance.

### Pilot dataset (deduplicated, 29,086 flows)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Random Forest | 0.9354 | 0.8226 |
| XGBoost | 0.9273 | 0.8042 |

The pilot's macro-F1 (~0.82) situates it between the hardest benchmark (UNSW-NB15) and the moderately separable corpora, presenting a realistic classification challenge. The leakage audit found no single feature exceeding 0.90 accuracy, and residual duplicates fell to 2.5% after deduplication.

See the paper for full analysis.

---

## Citation

If you use this code, please cite:

```bibtex
@article{sanober2026ids,
  title   = {Building Realistic {IoT} Intrusion Detection Datasets:
             From Benchmark Limitations to Design Guidelines},
  author  = {Sanober, Ifrah and Mir, Roohie Naaz},
  year    = {2026},
  note    = {Under review}
}
```

---

## License

Code in this repository is released under the [MIT License](LICENSE). The datasets used are subject to their own respective licenses — please refer to each dataset's official page for terms of use.
