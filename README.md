# IDS Benchmark Experiments

**Replication code for:**
> Sanober I, Mir RN. *Dataset Quality in Machine Learning for Intrusion Detection: An Empirical Benchmarking Study, Design Guidelines, and a Testbed-Validated Pilot.* (Under review.)

**Authors:** Ifrah Sanober, Roohie Naaz Mir
**Institution:** Department of Computer Science and Engineering, National Institute of Technology Srinagar, India
**ORCID:** [0000-0002-6860-2425](https://orcid.org/0000-0002-6860-2425), [0000-0002-6460-0684](https://orcid.org/0000-0002-6460-0684)

---

## Overview

This repository contains the complete experimental pipeline used to benchmark four ML/DL models across five widely-used IDS datasets, together with the scripts supporting the data-leakage analysis, metric robustness analysis, and pilot dataset construction and validation. Results from these experiments ground the empirical analysis, quantitative design guidelines, testbed roadmap, and pilot dataset validation presented in the paper.

**Models:** Random Forest, XGBoost, 1D-CNN, LSTM
**Datasets:** NSL-KDD, UNSW-NB15, CIC-IDS2017, BoT-IoT, ToN-IoT

---

## Repository Structure

```
├── notebooks/
│   ├── 01_dataset_exploration.ipynb   ← Load, profile, and preprocess all datasets
│   ├── 02_ml_models.ipynb             ← Random Forest + XGBoost experiments
│   ├── 03_dl_models.ipynb             ← 1D-CNN + LSTM experiments (HPC recommended)
│   └── 04_results_analysis.ipynb      ← Aggregate results, paper figures, LaTeX table
├── 02b_variance.py                    ← Multi-seed variance for RF & XGBoost (5 splits)
├── 02c_groupaware.py                  ← Duplicate-safe (group-aware) split: twin rates + ΔMacro-F1
├── 02d_extra_metrics.py               ← MCC and PR-AUC on the frozen Table 3 test split
├── deduplicate.py                     ← Per-class duplicate detection & removal
├── pilot_evaluation.py                ← Three-part leakage audit + RF/XGBoost on the pilot dataset
├── results/                           ← Auto-created: metrics JSON/CSV + variance results
├── figures/ , paper_figures/          ← Auto-created / paper-ready figures + LaTeX table
├── data/                              ← Place downloaded datasets here (see below)
├── requirements.txt                   ← Python dependencies
├── LICENSE                            ← MIT License
└── README.md
```

> Note: `02c_groupaware.py` and `02d_extra_metrics.py` are the two scripts added in this revision, following the existing `02b_variance.py` naming.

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
| 01 - Dataset Exploration | Local | 15-30 min |
| 02 - ML Models | Local | 1-3 hours |
| 03 - DL Models | HPC / GPU | 4-20 hours |
| 04 - Results Analysis | Local | < 5 min |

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

## Analysis & Pilot Scripts

These standalone scripts support the benchmark robustness and metric analysis (Section 3) and the pilot dataset construction and validation (Section 6) described in the paper. They run after the notebooks and reuse the same preprocessing conventions.

| Script | Purpose | Paper Reference |
|---|---|---|
| `02b_variance.py` | Re-evaluates RF and XGBoost across five independent stratified splits and reports mean ± std macro-F1, confirming results are stable rather than artefacts of a single partition | Section 3.5; Table 4 |
| `02c_groupaware.py` | Groups exact-duplicate feature vectors so no identical record spans the train/test boundary, then reports the per-dataset twin rate and the change in RF/XGBoost macro-F1 under group-aware vs stratified splitting; the stratified pass is run at the group-aware test fraction so only the grouping differs, not the split size | Section 3.5; Table 5 (also the group-aware part of the pilot leakage audit, Section 6.5) |
| `02d_extra_metrics.py` | Inference only. Loads the saved models and the frozen test split and computes the Matthews correlation coefficient and one-vs-rest macro/per-class PR-AUC (with the prevalence baseline), alongside accuracy and macro-F1, to show which metrics reflect true performance under extreme imbalance. Requires the trained RF/XGB models from notebook 02 in `results/` (`rf_<dataset>.pkl`, `xgb_<dataset>.json`); these are not committed, so re-run notebook 02 first if they are absent | Section 3.6; Table 6 |
| `deduplicate.py` | Detects and removes exact-duplicate flows per class from the raw pilot capture; reports per-class duplication rates | Section 6.2; Table 7 |
| `pilot_evaluation.py` | Performs the three-part leakage audit (identifier exclusion, single-feature discriminative test, and group-aware exact-duplicate split) and evaluates RF/XGBoost on the deduplicated pilot dataset with repeated-seed variance | Sections 6.5-6.6; Table 8 |

**Usage:**

```bash
# Multi-seed variance on the benchmark datasets (expects processed/*.npz from notebook 01)
python 02b_variance.py --seeds 5

# Group-aware duplicate-safe split on the benchmark datasets (expects processed/*.npz)
python 02c_groupaware.py

# MCC and PR-AUC on the frozen test split (inference only; expects the saved
# models from notebook 02 in results/ and processed/*.npz)
python 02d_extra_metrics.py

# Deduplicate the raw pilot capture
python deduplicate.py --input pilot_dataset.csv --output pilot_dataset_dedup.csv

# Three-part leakage audit + model evaluation on the deduplicated pilot dataset
python pilot_evaluation.py --input pilot_dataset_final.csv --output pilot_results/
```

**Note on the pilot dataset:** The pilot dataset itself is not included in this repository. It will be released publicly following completion of the full dataset-construction effort, subject to anonymisation of host-level identifiers. The scripts above document the exact processing and evaluation pipeline applied to it.

**Note on session-level leakage (Section 6.5):** A direct session-disjoint evaluation of the pilot is not reported as a leakage figure. Each attack class in the pilot is concentrated in one or two capture sessions, so holding whole sessions out shifts the train and test class distributions and the resulting score reflects that shift rather than session-level memorisation. The classes distributed across many sessions (benign traffic and denial of service) retain their accuracy under session-disjoint evaluation, while the concentrated classes do not. Broadening per-class session diversity so that cross-session generalisation can be measured directly is a requirement for the full dataset, not a property the pilot establishes.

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

Running `02b_variance.py` additionally writes `results/variance_ml.csv` and `results/variance_ml.json` (per-seed and aggregated macro-F1 for RF and XGBoost). `02c_groupaware.py` writes `results/groupaware_summary.csv` and `groupaware_raw.json` (per-dataset twin rates and group-aware vs stratified macro-F1), and `02d_extra_metrics.py` writes `results/extra_metrics.csv` and `extra_metrics_full.json` (MCC and macro/per-class PR-AUC).

---

## Reproducibility

All random seeds are fixed (`RANDOM_STATE = 42`). Train/test splits are stratified and deterministic. The robustness analysis (`02b_variance.py`) uses a fixed seed list (`[42, 7, 123, 2024, 999]`). Model hyperparameters are documented in each notebook and script. All results are saved as JSON and CSV for independent verification.

Key implementation decisions documented in the notebooks and scripts:

- **Data leakage prevention:** Identifier fields (IP, MAC, port, flow ID) and label-derived columns are excluded prior to training; the scaler is fit only on training data. Leakage is audited in three parts: identifier exclusion, a depth-limited single-feature discriminative probe, and a group-aware split that drives the train/test exact-duplicate twin rate to zero (`02c_groupaware.py`, `pilot_evaluation.py`)
- **Metric robustness:** Accuracy, macro-F1, MCC, and PR-AUC are reported together, since under extreme imbalance accuracy and MCC can be near-perfect while macro-F1 exposes minority-class failure (`02d_extra_metrics.py`)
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

The accuracy-macro-F1 gap exceeded 0.05 for every dataset, reaching 0.629 for the 1D-CNN on CIC-IDS2017, the largest single discrepancy observed (accuracy 0.7579 vs macro-F1 0.1288).

### Metric robustness (MCC and PR-AUC, Section 3.6)

Reporting MCC and PR-AUC alongside accuracy and macro-F1 shows which metrics are trustworthy under extreme imbalance. On CIC-IDS2017 the Random Forest reaches accuracy 0.999 and MCC 0.996, both near-perfect, while macro-F1 is 0.880, exposing minority-class failure that the count-weighted metrics conceal. On UNSW-NB15 all three metrics agree and are modest, confirming genuine difficulty rather than a metric artefact (Table 6).

### Leakage: duplicate-safe (group-aware) splitting (Section 3.5)

Grouping exact-duplicate feature vectors so none spans the train/test boundary changes XGBoost macro-F1 by at most about 0.02 across the five benchmarks (Table 5). UNSW-NB15 has roughly 45% duplicate test rows yet its score does not fall under group-aware splitting, and BoT-IoT contains no exact-duplicate vectors at all (twin rate 0.0%). Exact-duplicate overlap therefore does not explain the high benchmark scores; the BoT-IoT result reflects trivial class separability rather than leakage, and the dataset is recommended for down-weighting on that basis.

### Robustness (macro-F1, mean ± std over 5 splits)

| Dataset | Random Forest | XGBoost |
|---|---|---|
| NSL-KDD | 0.900 ± 0.015 | 0.935 ± 0.008 |
| UNSW-NB15 | 0.576 ± 0.004 | 0.585 ± 0.006 |
| CIC-IDS2017 | 0.864 ± 0.024 | 0.902 ± 0.012 |
| BoT-IoT | 0.994 ± 0.006 | 0.999 ± 0.001 |
| ToN-IoT | 0.968 ± 0.001 | 0.965 ± 0.002 |

All per-cell standard deviations are below 0.025, confirming stability across splits. The across-dataset spread is an order of magnitude larger, confirming that dataset choice, not partition choice, is the dominant source of evaluation variance.

### Pilot dataset (deduplicated, 29,880 unique flows across seven classes; six evaluable, MultiStageAttack held out of macro-averaging)

| Model | Accuracy | Macro-F1 | Macro-F1 (mean ± std, 5 seeds) |
|---|---|---|---|
| Random Forest | 0.9349 | 0.8213 | 0.822 ± 0.004 |
| XGBoost | 0.9277 | 0.8082 | 0.808 ± 0.006 |

The pilot's macro-F1 (~0.82) situates it between the hardest benchmark (UNSW-NB15) and the moderately separable corpora, presenting a realistic classification challenge. The three-part leakage audit found no single feature exceeding 0.90 accuracy (maximum 0.84), and residual exact duplicates fell to 2.5% after per-class deduplication.

See the paper for full analysis.

---

## Citation

If you use this code, please cite:

```bibtex
@article{sanober2026ids,
  title   = {Dataset Quality in Machine Learning for Intrusion Detection:
             An Empirical Benchmarking Study, Design Guidelines, and a
             Testbed-Validated Pilot},
  author  = {Sanober, Ifrah and Mir, Roohie Naaz},
  year    = {2026},
  note    = {Under review}
}
```

---

## License

Code in this repository is released under the [MIT License](LICENSE). The datasets used are subject to their own respective licenses; please refer to each dataset's official page for terms of use.
