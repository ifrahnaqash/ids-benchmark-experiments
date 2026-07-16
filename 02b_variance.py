#!/usr/bin/env python
# coding: utf-8
"""
Notebook 2b — Multi-Seed Variance for RF & XGBoost
===================================================
Addresses reviewer concern (R1 #8, R2 #2): Table 1 reports single-split
results to four decimals without variance estimates.

This script reuses the EXACT preprocessing from notebook 01 (the frozen
processed/*.npz splits) but reconstructs the full dataset by concatenating
the train and test partitions, then RE-SPLITS with a fresh stratified
80/20 split per seed. This produces data-split variance --- the quantity
the reviewers asked for --- rather than mere model-initialisation noise.

Model configurations are identical to notebook 02:
  RandomForest : 200 trees, unbounded depth, balanced class weight
  XGBoost      : 300 trees, depth 6, lr 0.1, multi:softmax, sample-weighted

Output:
  results/variance_ml.csv     — mean/std of accuracy & macro-F1 per cell
  results/variance_ml.json    — per-seed raw values
  Console                     — LaTeX-ready mean +/- std lines

Usage:
  python 02b_variance.py                 # 5 seeds, all datasets
  python 02b_variance.py --seeds 5
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import xgboost as xgb

warnings.filterwarnings('ignore')

PROCESSED_DIR = Path('./processed')
RESULTS_DIR   = Path('./results')
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_ORDER = ['NSL-KDD', 'UNSW-NB15', 'CIC-IDS2017', 'BoT-IoT', 'ToN-IoT']
SEEDS         = [42, 7, 123, 2024, 999]
TEST_SIZE     = 0.2


def load_full(ds_name):
    """
    Reconstruct the full (pre-split) dataset from the frozen npz partitions.
    Concatenating train+test recovers the complete preprocessed matrix, which
    we then re-split per seed. This preserves notebook 01's preprocessing
    (encoding, scaling, leakage-column exclusion) exactly.
    """
    save_name = ds_name.replace('-', '_').replace(' ', '_')
    npz  = np.load(PROCESSED_DIR / f'{save_name}.npz')
    with open(PROCESSED_DIR / f'{save_name}_meta.json') as f:
        meta = json.load(f)
    X = np.concatenate([npz['X_train'], npz['X_test']], axis=0)
    y = np.concatenate([npz['y_train'], npz['y_test']], axis=0)
    return X, y, meta['class_names'], meta['n_classes']


def eval_rf(X_tr, X_te, y_tr, y_te, seed):
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=None,
        class_weight='balanced', random_state=seed, n_jobs=-1)
    t0 = time.time()
    clf.fit(X_tr, y_tr)
    tt = time.time() - t0
    pred = clf.predict(X_te)
    return (accuracy_score(y_te, pred),
            f1_score(y_te, pred, average='macro', zero_division=0),
            f1_score(y_te, pred, average='weighted', zero_division=0),
            tt)


def eval_xgb(X_tr, X_te, y_tr, y_te, seed, n_classes):
    classes = np.unique(y_tr)
    w  = compute_class_weight('balanced', classes=classes, y=y_tr)
    sw = np.array([dict(zip(classes, w))[c] for c in y_tr])
    clf = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        objective='multi:softmax' if n_classes > 2 else 'binary:logistic',
        num_class=n_classes if n_classes > 2 else None,
        eval_metric='mlogloss' if n_classes > 2 else 'logloss',
        use_label_encoder=False, random_state=seed,
        n_jobs=-1, tree_method='hist', verbosity=0)
    t0 = time.time()
    clf.fit(X_tr, y_tr, sample_weight=sw, verbose=False)
    tt = time.time() - t0
    pred = clf.predict(X_te)
    return (accuracy_score(y_te, pred),
            f1_score(y_te, pred, average='macro', zero_division=0),
            f1_score(y_te, pred, average='weighted', zero_division=0),
            tt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=5)
    args = ap.parse_args()
    seeds = SEEDS[:args.seeds]

    print(f'Multi-seed variance over {len(seeds)} seeds: {seeds}\n')

    raw_records = []     # per-seed
    summary_rows = []    # aggregated

    for ds_name in DATASET_ORDER:
        try:
            X, y, class_names, n_classes = load_full(ds_name)
        except FileNotFoundError:
            print(f'[SKIP] {ds_name} — processed/*.npz not found')
            continue
        print(f'=== {ds_name}  (X={X.shape}, classes={n_classes}) ===')

        for model_name in ['RandomForest', 'XGBoost']:
            accs, mf1s, wf1s, times = [], [], [], []
            for seed in seeds:
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X, y, test_size=TEST_SIZE,
                    random_state=seed, stratify=y)
                if model_name == 'RandomForest':
                    acc, mf1, wf1, tt = eval_rf(X_tr, X_te, y_tr, y_te, seed)
                else:
                    acc, mf1, wf1, tt = eval_xgb(X_tr, X_te, y_tr, y_te,
                                                 seed, n_classes)
                accs.append(acc); mf1s.append(mf1)
                wf1s.append(wf1); times.append(tt)
                raw_records.append({
                    'dataset': ds_name, 'model': model_name, 'seed': seed,
                    'accuracy': round(acc, 4), 'macro_f1': round(mf1, 4),
                    'weighted_f1': round(wf1, 4),
                })
            row = {
                'dataset'      : ds_name,
                'model'        : model_name,
                'acc_mean'     : round(np.mean(accs), 4),
                'acc_std'      : round(np.std(accs), 4),
                'macrof1_mean' : round(np.mean(mf1s), 4),
                'macrof1_std'  : round(np.std(mf1s), 4),
                'wf1_mean'     : round(np.mean(wf1s), 4),
                'wf1_std'      : round(np.std(wf1s), 4),
                'n_seeds'      : len(seeds),
            }
            summary_rows.append(row)
            print(f'  {model_name:14s} '
                  f'macro-F1 = {row["macrof1_mean"]:.4f} '
                  f'± {row["macrof1_std"]:.4f}   '
                  f'acc = {row["acc_mean"]:.4f} ± {row["acc_std"]:.4f}')
        print()

    # Save
    summ = pd.DataFrame(summary_rows)
    summ.to_csv(RESULTS_DIR / 'variance_ml.csv', index=False)
    with open(RESULTS_DIR / 'variance_ml.json', 'w') as f:
        json.dump(raw_records, f, indent=2)

    print('=' * 60)
    print('  LaTeX-ready macro-F1 (mean $\\pm$ std)')
    print('=' * 60)
    for _, r in summ.iterrows():
        print(f'{r["dataset"]:14s} & {r["model"]:14s} & '
              f'{r["macrof1_mean"]:.3f} $\\pm$ {r["macrof1_std"]:.3f} \\\\')

    print(f'\nSaved: {RESULTS_DIR}/variance_ml.csv and variance_ml.json')
    print('\nNOTE: mean macro-F1 values should be close to your original')
    print('Table 1 single-split values. If they match, the variance is valid.')


if __name__ == '__main__':
    main()
