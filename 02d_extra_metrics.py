#!/usr/bin/env python3
# coding: utf-8
"""
02d_extra_metrics.py — MCC and PR-AUC for the frozen-split models
==================================================================
Addresses Reviewer 3 #1: under extreme imbalance, which metrics (MCC, PR-AUC)
better reflect true performance than accuracy / macro-F1?

INFERENCE ONLY. No training. Loads the models already saved by 02_ml_models.py
and the frozen processed/*.npz test partitions (the SAME split that produced
Table 2), then computes:
  - MCC               : Matthews correlation coefficient (multiclass)
  - macro PR-AUC      : mean one-vs-rest average precision across classes
  - per-class PR-AUC  : average precision per class, with the prevalence
                        baseline (a random classifier's PR-AUC = class prevalence)

Reports alongside the accuracy / macro-F1 already in Table 2 so the paper can
show, per dataset, how the imbalance-robust metrics compare.

Touches nothing outside ./results/ (writes results/extra_metrics.csv).

USAGE
  python 02d_extra_metrics.py
  python 02d_extra_metrics.py --datasets BoT-IoT CIC-IDS2017
"""

import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef, average_precision_score
from sklearn.preprocessing import label_binarize
import joblib
import xgboost as xgb

warnings.filterwarnings('ignore')

PROCESSED_DIR = Path('./processed')
RESULTS_DIR   = Path('./results')
DATASET_ORDER = ['NSL-KDD', 'UNSW-NB15', 'CIC-IDS2017', 'BoT-IoT', 'ToN-IoT']


def load_test(ds_name):
    save = ds_name.replace('-', '_').replace(' ', '_')
    npz  = np.load(PROCESSED_DIR / f'{save}.npz')
    with open(PROCESSED_DIR / f'{save}_meta.json') as f:
        meta = json.load(f)
    return npz['X_test'], npz['y_test'], meta['class_names'], meta['n_classes'], save


def pr_auc_block(y_true, proba, n_classes, class_names):
    """Macro and per-class one-vs-rest average precision, plus prevalence."""
    classes = list(range(n_classes))
    Y = label_binarize(y_true, classes=classes)
    if n_classes == 2:                      # label_binarize gives 1 column for binary
        Y = np.hstack([1 - Y, Y])
    per_class, prevalences = {}, {}
    aps = []
    for i, name in enumerate(class_names):
        prev = float(Y[:, i].mean())
        prevalences[name] = round(prev, 5)
        if Y[:, i].sum() == 0:              # class absent from test
            per_class[name] = None
            continue
        ap = average_precision_score(Y[:, i], proba[:, i])
        per_class[name] = round(float(ap), 4)
        aps.append(ap)
    macro_ap = round(float(np.mean(aps)), 4) if aps else None
    return macro_ap, per_class, prevalences


def run(ds_name):
    X_te, y_te, class_names, n_classes, save = load_test(ds_name)
    out = []
    # ---- Random Forest ----
    rf_path = RESULTS_DIR / f'rf_{save}.pkl'
    if rf_path.exists():
        rf = joblib.load(rf_path)
        pred  = rf.predict(X_te)
        proba = rf.predict_proba(X_te)
        # align proba columns to full class range (RF may drop absent classes)
        proba = _align_proba(proba, rf.classes_, n_classes)
        mcc = round(float(matthews_corrcoef(y_te, pred)), 4)
        macro_ap, per_cls, prev = pr_auc_block(y_te, proba, n_classes, class_names)
        out.append(dict(dataset=ds_name, model='RandomForest', mcc=mcc,
                        macro_pr_auc=macro_ap, per_class_pr_auc=per_cls,
                        class_prevalence=prev))
        print(f'  RF   MCC={mcc:.4f}  macro-PR-AUC={macro_ap}')
    else:
        print(f'  [skip] {rf_path} not found')
    # ---- XGBoost ----
    xgb_path = RESULTS_DIR / f'xgb_{save}.json'
    if xgb_path.exists():
        clf = xgb.XGBClassifier()
        clf.load_model(str(xgb_path))
        pred  = clf.predict(X_te)
        proba = clf.predict_proba(X_te)
        proba = _align_proba(proba, np.arange(proba.shape[1]), n_classes)
        mcc = round(float(matthews_corrcoef(y_te, pred)), 4)
        macro_ap, per_cls, prev = pr_auc_block(y_te, proba, n_classes, class_names)
        out.append(dict(dataset=ds_name, model='XGBoost', mcc=mcc,
                        macro_pr_auc=macro_ap, per_class_pr_auc=per_cls,
                        class_prevalence=prev))
        print(f'  XGB  MCC={mcc:.4f}  macro-PR-AUC={macro_ap}')
    else:
        print(f'  [skip] {xgb_path} not found')
    return out


def _align_proba(proba, model_classes, n_classes):
    """Map a model's proba columns onto the full 0..n_classes-1 range, filling
    absent classes with zeros. Guards against RF/XGB dropping classes unseen
    in training."""
    model_classes = np.asarray(model_classes).astype(int)
    if proba.shape[1] == n_classes and list(model_classes) == list(range(n_classes)):
        return proba
    full = np.zeros((proba.shape[0], n_classes))
    for j, c in enumerate(model_classes):
        if 0 <= c < n_classes:
            full[:, c] = proba[:, j]
    return full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='*', default=None)
    args = ap.parse_args()
    targets = args.datasets or DATASET_ORDER

    rows = []
    for ds in targets:
        print(f'\n=== {ds} ===')
        try:
            rows += run(ds)
        except FileNotFoundError:
            print(f'  [skip] processed/*.npz for {ds} not found')
        except Exception as e:
            import traceback; print(f'  [ERROR] {ds}: {e}'); traceback.print_exc()

    if not rows:
        print('\nNo results (are the saved models in results/?).'); return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # flat table
    flat = [{'dataset': r['dataset'], 'model': r['model'],
             'mcc': r['mcc'], 'macro_pr_auc': r['macro_pr_auc']} for r in rows]
    pd.DataFrame(flat).to_csv(RESULTS_DIR / 'extra_metrics.csv', index=False)
    with open(RESULTS_DIR / 'extra_metrics_full.json', 'w') as f:
        json.dump(rows, f, indent=2)

    print(f'\n{"="*60}\n  SUMMARY (MCC and macro PR-AUC)\n{"="*60}')
    print(pd.DataFrame(flat).to_string(index=False))
    print('\nPer-class PR-AUC vs prevalence (random-baseline) in '
          'results/extra_metrics_full.json')
    print('Saved: results/extra_metrics.csv and extra_metrics_full.json')
    print('\nReading guide: a class\'s PR-AUC should be read against its')
    print('prevalence — a random classifier scores PR-AUC = prevalence, so on')
    print('BoT-IoT (DDoS/DoS prevalence ~0.5 each) a high macro-PR-AUC is less')
    print('impressive than on a balanced set. MCC, unlike accuracy, falls')
    print('toward 0 when a model predicts the majority class only.')


if __name__ == '__main__':
    main()
