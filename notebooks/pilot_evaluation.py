"""
Pilot Dataset Model Evaluation
===============================
Runs Random Forest and XGBoost on the pilot dataset using the SAME
methodology as the benchmark experiments (Section III), so results are
directly comparable to Table 1.

Methodology (identical to benchmark experiments):
  - 80/20 stratified split, random_state=42
  - StandardScaler fit on train only
  - Balanced class weights (RF) / sample weights (XGBoost)
  - Metrics: accuracy, macro-F1, weighted-F1, per-class F1
  - Leakage prevention: IP/port/identifier columns dropped

Usage:
    python pilot_evaluation.py --input pilot_dataset.csv --output pilot_results/
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight
import xgboost as xgb

warnings.filterwarnings('ignore')

RANDOM_STATE = 42
TEST_SIZE    = 0.2
N_JOBS       = -1

# Columns to drop — identifiers and leakage-prone fields
# (matches the leakage-prevention approach used in benchmark loaders)
LEAKAGE_COLS = [
    'id', 'expiration_id',
    'src_ip', 'dst_ip', 'src_mac', 'dst_mac',
    'src_oui', 'dst_oui', 'src_port', 'dst_port',
    'vlan_id', 'tunnel_id',
    'bidirectional_first_seen_ms', 'bidirectional_last_seen_ms',
    'src2dst_first_seen_ms', 'src2dst_last_seen_ms',
    'dst2src_first_seen_ms', 'dst2src_last_seen_ms',
    'application_name', 'application_category_name',
    'application_is_guessed', 'application_confidence',
    'requested_server_name', 'client_fingerprint',
    'server_fingerprint', 'user_agent', 'content_type',
    'ATT&CK', 'is_attack',   # these are label-derived — must drop
]


def load_pilot(path):
    df = pd.read_csv(path, low_memory=False)
    print(f'Loaded pilot dataset: {df.shape}')
    print(f'Class distribution:\n{df["Label"].value_counts()}\n')

    label_col = 'Label'

    # Drop leakage / identifier columns
    drop = [c for c in LEAKAGE_COLS if c in df.columns]
    df.drop(columns=drop, inplace=True)
    print(f'Dropped {len(drop)} identifier/leakage columns')

    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(df[label_col].astype(str))
    class_names = list(le.classes_)

    # Features — numeric only
    X = df.drop(columns=[label_col]).select_dtypes(include=[np.number])
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.fillna(X.median(), inplace=True)

    print(f'Feature matrix: {X.shape}')
    print(f'Classes: {class_names}\n')

    return X.values, y, class_names, list(X.columns)


def collect_metrics(y_true, y_pred, class_names, model, train_time):
    labels_in_test = sorted(set(y_true) | set(y_pred))
    active_names   = [class_names[i] for i in labels_in_test]
    report = classification_report(
        y_true, y_pred, labels=labels_in_test,
        target_names=active_names, output_dict=True, zero_division=0
    )
    return {
        'model'       : model,
        'train_time_s': round(train_time, 2),
        'accuracy'    : round(accuracy_score(y_true, y_pred), 4),
        'macro_f1'    : round(f1_score(y_true, y_pred, average='macro',    zero_division=0), 4),
        'weighted_f1' : round(f1_score(y_true, y_pred, average='weighted', zero_division=0), 4),
        'macro_prec'  : round(precision_score(y_true, y_pred, average='macro', zero_division=0), 4),
        'macro_rec'   : round(recall_score(y_true, y_pred, average='macro',    zero_division=0), 4),
        'per_class'   : report,
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=labels_in_test).tolist(),
        'class_names' : active_names,
    }


def run_rf(X_tr, X_te, y_tr, y_te, class_names):
    print('Training Random Forest...')
    t0 = time.time()
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=None,
        class_weight='balanced',
        random_state=RANDOM_STATE, n_jobs=N_JOBS
    )
    clf.fit(X_tr, y_tr)
    tt = time.time() - t0
    m = collect_metrics(y_te, clf.predict(X_te), class_names, 'RandomForest', tt)
    print(f'  Accuracy={m["accuracy"]}  Macro-F1={m["macro_f1"]}  Time={tt:.1f}s\n')
    return m, clf


def run_xgb(X_tr, X_te, y_tr, y_te, class_names):
    print('Training XGBoost...')
    n_classes = len(np.unique(y_tr))
    classes = np.unique(y_tr)
    weights = compute_class_weight('balanced', classes=classes, y=y_tr)
    sw = np.array([dict(zip(classes, weights))[c] for c in y_tr])

    t0 = time.time()
    clf = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        objective='multi:softmax', num_class=n_classes,
        eval_metric='mlogloss', use_label_encoder=False,
        random_state=RANDOM_STATE, n_jobs=N_JOBS, tree_method='hist'
    )
    clf.fit(X_tr, y_tr, sample_weight=sw, verbose=False)
    tt = time.time() - t0
    m = collect_metrics(y_te, clf.predict(X_te), class_names, 'XGBoost', tt)
    print(f'  Accuracy={m["accuracy"]}  Macro-F1={m["macro_f1"]}  Time={tt:.1f}s\n')
    return m, clf


def leakage_audit(X, y, class_names, feature_names):
    """
    Reviewer-requested leakage audit.
    Checks for features that trivially predict the label.
    """
    print('=' * 55)
    print('  LEAKAGE AUDIT')
    print('=' * 55)

    # 1. Single-feature predictive power — train RF on each feature alone
    from sklearn.tree import DecisionTreeClassifier
    print('\nSingle-feature accuracy (top 10 most predictive):')
    single_scores = []
    for i, fname in enumerate(feature_names):
        Xi = X[:, i:i+1]
        clf = DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE)
        # quick 3-fold
        from sklearn.model_selection import cross_val_score
        try:
            score = cross_val_score(clf, Xi, y, cv=3, scoring='accuracy').mean()
            single_scores.append((fname, score))
        except Exception:
            pass
    single_scores.sort(key=lambda x: x[1], reverse=True)
    for fname, score in single_scores[:10]:
        flag = '  <-- HIGH (potential leakage)' if score > 0.90 else ''
        print(f'  {fname:35s} {score:.4f}{flag}')

    # 2. Duplicate flow check
    print('\nDuplicate flow check:')
    df_check = pd.DataFrame(X)
    n_dupes = df_check.duplicated().sum()
    print(f'  Exact duplicate feature rows: {n_dupes} '
          f'({100*n_dupes/len(df_check):.2f}%)')

    return single_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input',  default='pilot_dataset.csv')
    ap.add_argument('--output', default='pilot_results')
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    # Load
    X, y, class_names, feature_names = load_pilot(args.input)

    # Leakage audit (reviewer request)
    single_scores = leakage_audit(X, y, class_names, feature_names)

    # Split
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=y
    )

    # Scale
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    print('\n' + '=' * 55)
    print('  MODEL EVALUATION ON PILOT DATASET')
    print('=' * 55 + '\n')

    all_metrics = []
    rf_m, _  = run_rf(X_tr, X_te, y_tr, y_te, class_names)
    xgb_m, _ = run_xgb(X_tr, X_te, y_tr, y_te, class_names)
    all_metrics = [rf_m, xgb_m]

    # ── Repeated-seed variance (reviewer request) ──────────────
    print('=' * 55)
    print('  REPEATED-SEED VARIANCE (5 seeds)')
    print('=' * 55)
    seeds = [42, 7, 123, 2024, 999]
    for model_name in ['RandomForest', 'XGBoost']:
        f1s = []
        for seed in seeds:
            Xtr, Xte, ytr, yte = train_test_split(
                X, y, test_size=TEST_SIZE, random_state=seed, stratify=y
            )
            sc = StandardScaler()
            Xtr = sc.fit_transform(Xtr); Xte = sc.transform(Xte)
            if model_name == 'RandomForest':
                clf = RandomForestClassifier(
                    n_estimators=200, class_weight='balanced',
                    random_state=seed, n_jobs=N_JOBS)
                clf.fit(Xtr, ytr)
            else:
                classes = np.unique(ytr)
                w = compute_class_weight('balanced', classes=classes, y=ytr)
                sw = np.array([dict(zip(classes, w))[c] for c in ytr])
                clf = xgb.XGBClassifier(
                    n_estimators=300, max_depth=6, learning_rate=0.1,
                    objective='multi:softmax', num_class=len(classes),
                    eval_metric='mlogloss', use_label_encoder=False,
                    random_state=seed, n_jobs=N_JOBS, tree_method='hist')
                clf.fit(Xtr, ytr, sample_weight=sw, verbose=False)
            f1 = f1_score(yte, clf.predict(Xte), average='macro', zero_division=0)
            f1s.append(f1)
        print(f'  {model_name}: macro-F1 = {np.mean(f1s):.4f} '
              f'± {np.std(f1s):.4f} (n=5 seeds)')

    # Save results
    with open(out / 'pilot_metrics.json', 'w') as f:
        json.dump(all_metrics, f, indent=2)

    summary = pd.DataFrame([{
        'model'      : m['model'],
        'accuracy'   : m['accuracy'],
        'macro_f1'   : m['macro_f1'],
        'weighted_f1': m['weighted_f1'],
        'macro_prec' : m['macro_prec'],
        'macro_rec'  : m['macro_rec'],
    } for m in all_metrics])
    summary.to_csv(out / 'pilot_summary.csv', index=False)

    print('\n' + '=' * 55)
    print('  PER-CLASS F1 (for paper table)')
    print('=' * 55)
    for m in all_metrics:
        print(f'\n{m["model"]}:')
        for cls in m['class_names']:
            f1 = m['per_class'][cls]['f1-score']
            print(f'  {cls:15s} F1={f1:.4f}')

    print(f'\nResults saved to {out}/')
    print('\nSUMMARY:')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
