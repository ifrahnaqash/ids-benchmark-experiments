#!/usr/bin/env python
# coding: utf-8

# # Notebook 2 — Classical ML Models (Random Forest & XGBoost)
# 
# **Paper:** Building Realistic IoT Intrusion Detection Datasets: From Benchmark Limitations to Design Guidelines  
# **Authors:** Ifrah Sanober, Roohie Naaz Mir — NIT Srinagar
# 
# **Prerequisites:** Run `01_dataset_exploration.ipynb` first to generate the `processed/` folder.
# 
# This notebook trains and evaluates:
# - **Random Forest** (balanced class weights, 200 trees)
# - **XGBoost** (balanced sample weights, histogram method)
# 
# across all five IDS datasets and saves full metrics for aggregation.

# ## 0. Imports & Configuration

# In[1]:


import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.utils.class_weight import compute_class_weight
import xgboost as xgb
import joblib

warnings.filterwarnings('ignore')

plt.rcParams.update({'font.family': 'serif', 'font.size': 11, 'figure.dpi': 120})

RANDOM_STATE  = 42
N_JOBS        = -1

PROCESSED_DIR = Path('./processed')
RESULTS_DIR   = Path('./results')
FIGURES_DIR   = Path('./figures')

for d in [RESULTS_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DATASET_ORDER = ['NSL-KDD', 'UNSW-NB15', 'CIC-IDS2017', 'BoT-IoT', 'ToN-IoT']

print('Ready.')


# ## 1. Load Processed Splits

# In[2]:


def load_processed(ds_name):
    save_name = ds_name.replace('-', '_').replace(' ', '_')
    npz  = np.load(PROCESSED_DIR / f'{save_name}.npz')
    with open(PROCESSED_DIR / f'{save_name}_meta.json') as f:
        meta = json.load(f)
    return {
        'X_train'    : npz['X_train'],
        'X_test'     : npz['X_test'],
        'y_train'    : npz['y_train'],
        'y_test'     : npz['y_test'],
        'class_names': meta['class_names'],
        'n_classes'  : meta['n_classes'],
    }

datasets = {}
for ds in DATASET_ORDER:
    try:
        datasets[ds] = load_processed(ds)
        d = datasets[ds]
        print(f'  {ds}: train={d["X_train"].shape}, test={d["X_test"].shape}, classes={d["n_classes"]}')
    except FileNotFoundError:
        print(f'  [SKIP] {ds} — not found in processed/. Run notebook 01 first.')


# ## 2. Metric Utilities

# In[5]:


def collect_metrics(y_true, y_pred, class_names, dataset, model, train_time):
    """
    Robust metric collection that handles the case where one or more classes
    present in training are absent from the test split (common with rare/minority
    classes in imbalanced IDS datasets).

    Strategy:
      - labels_in_test  : integer class indices actually seen in y_true or y_pred
      - active_names    : the corresponding class name strings
      - Missing classes are reported separately and assigned F1=0 in per_class,
        which is the correct treatment — the model never encountered them at test time.
    """
    # Classes present in the test split (union of true and predicted)
    labels_in_test = sorted(set(y_true) | set(y_pred))
    active_names   = [class_names[i] for i in labels_in_test]

    # Report which classes are missing from the test set
    all_labels   = list(range(len(class_names)))
    missing_idxs = [i for i in all_labels if i not in labels_in_test]
    if missing_idxs:
        missing_names = [class_names[i] for i in missing_idxs]
        print(f'    [INFO] Classes absent from test split (assigned F1=0): {missing_names}')

    # classification_report over classes present in test
    report = classification_report(
        y_true, y_pred,
        labels=labels_in_test,
        target_names=active_names,
        output_dict=True,
        zero_division=0
    )

    # Inject missing classes as zero-rows so downstream code has a complete picture
    for i in missing_idxs:
        report[class_names[i]] = {'precision': 0.0, 'recall': 0.0,
                                   'f1-score': 0.0, 'support': 0}

    return {
        'dataset'         : dataset,
        'model'           : model,
        'train_time_s'    : round(train_time, 2),
        'accuracy'        : round(accuracy_score(y_true, y_pred), 4),
        'macro_f1'        : round(f1_score(y_true, y_pred, average='macro',    zero_division=0), 4),
        'weighted_f1'     : round(f1_score(y_true, y_pred, average='weighted', zero_division=0), 4),
        'macro_prec'      : round(precision_score(y_true, y_pred, average='macro',    zero_division=0), 4),
        'macro_rec'       : round(recall_score(y_true, y_pred,    average='macro',    zero_division=0), 4),
        'per_class'       : report,
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=labels_in_test).tolist(),
        'class_names'     : class_names,       # full list (including missing)
        'active_classes'  : active_names,      # classes actually in test split
        'missing_classes' : [class_names[i] for i in missing_idxs],
    }

print('Metric utilities defined.')


# ## 3. Random Forest

# In[7]:


rf_metrics_all = []

for ds_name, data in datasets.items():
    print(f'\n{"─"*50}')
    print(f'  Random Forest → {ds_name}')
    print(f'{"─"*50}')

    clf = RandomForestClassifier(
        n_estimators  = 200,
        max_depth     = None,
        class_weight  = 'balanced',
        random_state  = RANDOM_STATE,
        n_jobs        = N_JOBS,
    )

    t0 = time.time()
    clf.fit(data['X_train'], data['y_train'])
    train_time = time.time() - t0

    y_pred   = clf.predict(data['X_test'])
    metrics  = collect_metrics(
        data['y_test'], y_pred,
        data['class_names'], ds_name, 'RandomForest', train_time
    )
    rf_metrics_all.append(metrics)

    print(f'  Accuracy   = {metrics["accuracy"]}')
    print(f'  Macro-F1   = {metrics["macro_f1"]}')
    print(f'  W-F1       = {metrics["weighted_f1"]}')
    print(f'  Train time = {train_time:.1f}s')

    # Save model
    save_name = ds_name.replace('-', '_')
    joblib.dump(clf, RESULTS_DIR / f'rf_{save_name}.pkl')

print('\n✓ Random Forest complete.')


# ## 4. XGBoost

# In[9]:


xgb_metrics_all = []

for ds_name, data in datasets.items():
    print(f'\n{"─"*50}')
    print(f'  XGBoost → {ds_name}')
    print(f'{"─"*50}')

    n_classes = data['n_classes']

    # Balanced sample weights
    classes = np.unique(data['y_train'])
    weights = compute_class_weight('balanced', classes=classes, y=data['y_train'])
    sample_weights = np.array([dict(zip(classes, weights))[c] for c in data['y_train']])

    clf = xgb.XGBClassifier(
        n_estimators      = 300,
        max_depth         = 6,
        learning_rate     = 0.1,
        objective         = 'multi:softmax' if n_classes > 2 else 'binary:logistic',
        num_class         = n_classes if n_classes > 2 else None,
        eval_metric       = 'mlogloss' if n_classes > 2 else 'logloss',
        use_label_encoder = False,
        random_state      = RANDOM_STATE,
        n_jobs            = N_JOBS,
        tree_method       = 'hist',
        verbosity         = 0,
    )

    t0 = time.time()
    clf.fit(data['X_train'], data['y_train'],
            sample_weight=sample_weights, verbose=False)
    train_time = time.time() - t0

    y_pred  = clf.predict(data['X_test'])
    metrics = collect_metrics(
        data['y_test'], y_pred,
        data['class_names'], ds_name, 'XGBoost', train_time
    )
    xgb_metrics_all.append(metrics)

    print(f'  Accuracy   = {metrics["accuracy"]}')
    print(f'  Macro-F1   = {metrics["macro_f1"]}')
    print(f'  W-F1       = {metrics["weighted_f1"]}')
    print(f'  Train time = {train_time:.1f}s')

    save_name = ds_name.replace('-', '_')
    clf.save_model(str(RESULTS_DIR / f'xgb_{save_name}.json'))

print('\n✓ XGBoost complete.')


# ## 5. Confusion Matrix Plots

# In[11]:


def plot_confusion_matrix(metrics, figures_dir):
    cm     = np.array(metrics['confusion_matrix'])
    names  = [n[:14] for n in metrics['class_names']]
    sz     = max(6, len(names))

    fig, ax = plt.subplots(figsize=(sz, sz - 1))
    sns.heatmap(
        cm, annot=(len(names) <= 12), fmt='d',
        cmap='Blues', xticklabels=names, yticklabels=names, ax=ax
    )
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(f"Confusion Matrix — {metrics['model']} on {metrics['dataset']}")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    out = figures_dir / f"cm_{metrics['model']}_{metrics['dataset'].replace('-','_')}.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

for m in rf_metrics_all + xgb_metrics_all:
    plot_confusion_matrix(m, FIGURES_DIR)


# ## 6. Per-Class F1 Plots

# In[13]:


def plot_per_class_f1(metrics, figures_dir):
    report  = metrics['per_class']
    classes = [k for k in report if k not in ['accuracy', 'macro avg', 'weighted avg']]
    f1s     = [report[c]['f1-score'] for c in classes]
    colors  = ['tomato' if f < 0.5 else 'steelblue' for f in f1s]
    classes_short = [c[:16] for c in classes]

    fig, ax = plt.subplots(figsize=(max(8, len(classes)), 4))
    ax.barh(classes_short, f1s, color=colors)
    ax.axvline(0.5, linestyle='--', color='gray', linewidth=0.8)
    ax.set_xlabel('F1-Score')
    ax.set_title(f"Per-Class F1 — {metrics['model']} on {metrics['dataset']}")
    ax.set_xlim(0, 1.05)
    plt.tight_layout()
    out = figures_dir / f"perclass_{metrics['model']}_{metrics['dataset'].replace('-','_')}.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

for m in rf_metrics_all + xgb_metrics_all:
    plot_per_class_f1(m, FIGURES_DIR)


# ## 7. Save Results

# In[15]:


all_ml_metrics = rf_metrics_all + xgb_metrics_all

# Full JSON (per-class + confusion matrices)
with open(RESULTS_DIR / 'full_metrics_ml.json', 'w') as f:
    json.dump(all_ml_metrics, f, indent=2)

# Summary CSV
summary_rows = [{
    'dataset'     : m['dataset'],
    'model'       : m['model'],
    'accuracy'    : m['accuracy'],
    'macro_f1'    : m['macro_f1'],
    'weighted_f1' : m['weighted_f1'],
    'macro_prec'  : m['macro_prec'],
    'macro_rec'   : m['macro_rec'],
    'train_time_s': m['train_time_s'],
} for m in all_ml_metrics]

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(RESULTS_DIR / 'summary_ml.csv', index=False)

print('Results saved.')
print(summary_df)


# In[17]:


print('='*55)
print('  NOTEBOOK 2 COMPLETE')
print('='*55)
print('  Next: Run 03_dl_models.ipynb (on HPC recommended)')

