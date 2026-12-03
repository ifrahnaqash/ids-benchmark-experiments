#!/usr/bin/env python3
# coding: utf-8
"""
02c_groupaware.py — Group-aware (duplicate-safe) split robustness check
========================================================================
Addresses the reviewer concern raised independently by all three reviewers
(R1 #2, R2 #3, R2 #4, R3 BoT-IoT): random stratified splitting may place
exact-duplicate / correlated records in BOTH train and test, inflating
scores. In particular XGBoost reaches macro-F1 = 1.0000 on BoT-IoT.

WHAT THIS DOES
--------------
For each of the five datasets, operating ONLY on the frozen processed/*.npz
splits (no re-preprocessing, nothing else touched):

  1. Reconstructs the full matrix  X = [X_train ; X_test],  y = [y_train ; y_test]
     — identical to 02b_variance.py, so preprocessing cannot silently diverge.
  2. Groups EXACT-duplicate feature rows (hash of the row) into groups.
     Reports the duplicate rate and the largest duplicate group.
  3. Runs TWO split protocols, 5 seeds each, for RF and XGBoost:
        - stratified     : train_test_split(stratify=y)        [the paper's current protocol]
        - group-aware    : StratifiedGroupKFold on the groups  [no group straddles the boundary]
  4. For every (dataset, model, protocol) reports macro-F1 mean +/- std, the
     achieved test fraction, and — the key evidence — the percentage of TEST
     rows whose EXACT feature vector also occurs in TRAIN (the "twin rate").
     Stratified leaves this high where duplicates exist; group-aware drives
     it to 0.00%.

HONESTY GUARDRAIL (carried over verbatim in spirit from phase2a_validate.py)
---------------------------------------------------------------------------
Grouping is EXACT feature-vector equality. Driving the twin rate to zero
removes DUPLICATE leakage. It says NOTHING about flows that share a session,
host, or time window without being byte-identical, so nothing here licenses
the phrase "leakage-free". Report it as "exact-duplicate leakage removed".

Also note (from the BoT-IoT analysis): a score can stay near-perfect under
group-aware splitting and still be a WEAK benchmark — BoT-IoT is 99.97%
attack traffic, so trivial class separability, not leakage, drives its 1.0.
Group-aware splitting tests the leakage hypothesis; it does not rescue a
dataset whose class distribution is itself degenerate.

Group-aware splitting CANNOT hit an exact 80/20, because a duplicate group is
indivisible. The achieved test fraction is reported per dataset; it will
drift from 0.20. The stratified pass is ALSO run at the group-aware achieved
fraction (--match) so the only difference left is the grouping, not the size.

USAGE
-----
  python 02c_groupaware.py                 # all datasets, RF+XGB, 5 seeds, both protocols
  python 02c_groupaware.py --seeds 5
  python 02c_groupaware.py --datasets BoT-IoT UNSW-NB15
  python 02c_groupaware.py --no-match      # stratified at 0.20 instead of matched fraction

Writes:  results/groupaware_summary.csv   (one row per dataset/model/protocol)
         results/groupaware_raw.json       (per-seed values)
Touches nothing outside ./results/.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import xgboost as xgb

warnings.filterwarnings('ignore')

PROCESSED_DIR = Path('./processed')
RESULTS_DIR   = Path('./results')
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_ORDER = ['NSL-KDD', 'UNSW-NB15', 'CIC-IDS2017', 'BoT-IoT', 'ToN-IoT']
SEEDS         = [42, 7, 123, 2024, 999]
TEST_SIZE     = 0.20


# ----------------------------------------------------------------------------
# Data loading (identical interface to 02b_variance.py)
# ----------------------------------------------------------------------------
def load_full(ds_name):
    save = ds_name.replace('-', '_').replace(' ', '_')
    npz  = np.load(PROCESSED_DIR / f'{save}.npz')
    with open(PROCESSED_DIR / f'{save}_meta.json') as f:
        meta = json.load(f)
    X = np.concatenate([npz['X_train'], npz['X_test']], axis=0)
    y = np.concatenate([npz['y_train'], npz['y_test']], axis=0)
    return X, y, meta['class_names'], meta['n_classes']


def duplicate_groups(X):
    """Assign a group id to each row; identical feature rows share an id.
    Hash each row's bytes — exact equality only."""
    # Row-wise hash via pandas (robust, handles float64 exactly through bytes)
    key = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()
    _, gid, counts = np.unique(key, return_inverse=True, return_counts=True)
    in_group = counts[gid] > 1
    stats = {
        'n_rows'            : int(len(X)),
        'n_distinct_rows'   : int(counts.size),
        'rows_in_dup_pct'   : round(100 * in_group.mean(), 2),
        'largest_group'     : int(counts.max()),
        'largest_group_pct' : round(100 * counts.max() / len(X), 2),
    }
    return gid, stats


def twin_rate(gid, tr_idx, te_idx):
    """Percentage of TEST rows whose exact feature vector (group) also
    appears in TRAIN. This is the quantity the duplicate-leakage argument
    turns on."""
    train_groups = np.unique(gid[tr_idx])
    twins = np.isin(gid[te_idx], train_groups).sum()
    return round(100 * twins / len(te_idx), 2)


# ----------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------
def split_stratified(X, y, seed, test_frac):
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=test_frac,
                              random_state=seed, stratify=y)
    return tr, te


def split_group_aware(X, y, gid, seed):
    """StratifiedGroupKFold: no group straddles train/test. The number of
    folds fixes the nominal test fraction (~1/n_splits); the achieved fraction
    drifts because groups are indivisible."""
    n_splits = max(2, int(round(1 / TEST_SIZE)))   # 5 -> ~20% test
    sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr, te = next(sgk.split(X, y, groups=gid))
    # safety: assert no straddling group
    straddle = np.intersect1d(np.unique(gid[tr]), np.unique(gid[te]))
    if len(straddle):
        raise AssertionError(f'{len(straddle)} groups straddle the split')
    return tr, te


# ----------------------------------------------------------------------------
# Models (configurations identical to 02_ml_models.py / 02b_variance.py)
# ----------------------------------------------------------------------------
def eval_rf(X_tr, X_te, y_tr, y_te, seed):
    clf = RandomForestClassifier(n_estimators=200, max_depth=None,
                                 class_weight='balanced',
                                 random_state=seed, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    return (accuracy_score(y_te, pred),
            f1_score(y_te, pred, average='macro', zero_division=0))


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
    clf.fit(X_tr, y_tr, sample_weight=sw, verbose=False)
    pred = clf.predict(X_te)
    return (accuracy_score(y_te, pred),
            f1_score(y_te, pred, average='macro', zero_division=0))


# ----------------------------------------------------------------------------
# Per-dataset driver
# ----------------------------------------------------------------------------
def run_dataset(ds_name, seeds, match, models):
    print(f'\n{"="*70}\n  {ds_name}\n{"="*70}')
    X, y, class_names, n_classes = load_full(ds_name)
    gid, dup = duplicate_groups(X)
    print(f'  rows={dup["n_rows"]:,}  distinct={dup["n_distinct_rows"]:,}  '
          f'in-duplicate={dup["rows_in_dup_pct"]}%  '
          f'largest-group={dup["largest_group"]:,} ({dup["largest_group_pct"]}%)')

    # First pass: determine group-aware achieved fraction (seed 42) so the
    # stratified-matched pass can equalise test size.
    tr0, te0 = split_group_aware(X, y, gid, SEEDS[0])
    ga_frac = len(te0) / len(y)
    strat_frac = ga_frac if match else TEST_SIZE
    print(f'  group-aware achieved test fraction = {ga_frac:.4f}'
          + (f'  (stratified matched to this)' if match
             else f'  (stratified held at {TEST_SIZE})'))

    rows, raw = [], []
    protocols = [('stratified', strat_frac, False),
                 ('group-aware', None, True)]

    for proto_name, frac, is_group in protocols:
        for model_name in models:
            accs, mf1s, twins, fracs = [], [], [], []
            for seed in seeds:
                if is_group:
                    tr, te = split_group_aware(X, y, gid, seed)
                else:
                    tr, te = split_stratified(X, y, seed, frac)
                tw = twin_rate(gid, tr, te)
                fr = len(te) / len(y)
                Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
                if model_name == 'RandomForest':
                    acc, mf1 = eval_rf(Xtr, Xte, ytr, yte, seed)
                else:
                    acc, mf1 = eval_xgb(Xtr, Xte, ytr, yte, seed, n_classes)
                accs.append(acc); mf1s.append(mf1); twins.append(tw); fracs.append(fr)
                raw.append({'dataset': ds_name, 'model': model_name,
                            'protocol': proto_name, 'seed': seed,
                            'accuracy': round(acc, 4), 'macro_f1': round(mf1, 4),
                            'twin_pct': tw, 'test_fraction': round(fr, 4)})
            row = {
                'dataset'        : ds_name,
                'model'          : model_name,
                'protocol'       : proto_name,
                'macro_f1_mean'  : round(float(np.mean(mf1s)), 4),
                'macro_f1_std'   : round(float(np.std(mf1s)), 4),
                'acc_mean'       : round(float(np.mean(accs)), 4),
                'twin_pct_mean'  : round(float(np.mean(twins)), 2),
                'test_frac_mean' : round(float(np.mean(fracs)), 4),
                'n_seeds'        : len(seeds),
            }
            rows.append(row)
            print(f'  {proto_name:12s} {model_name:13s} '
                  f'macro-F1 = {row["macro_f1_mean"]:.4f} ± {row["macro_f1_std"]:.4f} '
                  f'| twin-rate = {row["twin_pct_mean"]:5.2f}% '
                  f'| test = {row["test_frac_mean"]:.3f}')

    # Per-dataset delta (group-aware minus stratified) for quick reading
    for model_name in models:
        s = next(r for r in rows if r['model']==model_name and r['protocol']=='stratified')
        g = next(r for r in rows if r['model']==model_name and r['protocol']=='group-aware')
        delta = round(g['macro_f1_mean'] - s['macro_f1_mean'], 4)
        twin_drop = f'{s["twin_pct_mean"]}% -> {g["twin_pct_mean"]}%'
        print(f'  >> {model_name}: macro-F1 {s["macro_f1_mean"]:.4f} (strat) '
              f'-> {g["macro_f1_mean"]:.4f} (group)  Δ={delta:+.4f}  '
              f'| twin {twin_drop}')
    return rows, raw, dup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--datasets', nargs='*', default=None)
    ap.add_argument('--models', nargs='*', default=['RandomForest', 'XGBoost'])
    ap.add_argument('--no-match', action='store_true',
                    help='hold stratified at 0.20 instead of matching the '
                         'group-aware achieved fraction')
    args = ap.parse_args()

    seeds   = SEEDS[:args.seeds]
    targets = args.datasets or DATASET_ORDER
    match   = not args.no_match

    bad = [d for d in targets if d not in DATASET_ORDER]
    if bad:
        print(f'[ERROR] unknown dataset(s): {bad}  (known: {DATASET_ORDER})')
        return

    print(f'Group-aware robustness check')
    print(f'  datasets : {targets}')
    print(f'  models   : {args.models}')
    print(f'  seeds    : {seeds}')
    print(f'  matching : stratified test fraction '
          f'{"matched to group-aware" if match else "held at 0.20"}')

    t0 = time.time()
    all_rows, all_raw, all_dup = [], [], []
    for ds in targets:
        try:
            rows, raw, dup = run_dataset(ds, seeds, match, args.models)
            all_rows += rows; all_raw += raw
            all_dup.append({'dataset': ds, **dup})
        except FileNotFoundError:
            print(f'  [SKIP] {ds} — processed/*.npz not found')
        except Exception as e:
            import traceback
            print(f'  [ERROR] {ds}: {type(e).__name__}: {e}')
            traceback.print_exc()

    if not all_rows:
        print('No results produced.')
        return

    summ = pd.DataFrame(all_rows)
    summ.to_csv(RESULTS_DIR / 'groupaware_summary.csv', index=False)
    with open(RESULTS_DIR / 'groupaware_raw.json', 'w') as f:
        json.dump(all_raw, f, indent=2)

    print(f'\n{"="*70}\n  SUMMARY (all datasets)\n{"="*70}')
    show = summ[['dataset','model','protocol','macro_f1_mean','macro_f1_std',
                 'twin_pct_mean','test_frac_mean']]
    print(show.to_string(index=False))

    print(f'\n{"="*70}\n  DUPLICATE STRUCTURE\n{"="*70}')
    print(pd.DataFrame(all_dup)[['dataset','rows_in_dup_pct','largest_group',
                                 'largest_group_pct','n_distinct_rows']].to_string(index=False))

    print(f'\nSaved: results/groupaware_summary.csv and groupaware_raw.json')
    print(f'[{time.time()-t0:.0f}s total]')
    print('\nReading guide:')
    print('  twin_pct_mean  = % of test rows with an exact feature twin in train.')
    print('                   Stratified: high where duplicates exist. Group-aware: ~0.')
    print('  If macro-F1 FALLS from stratified to group-aware AND twin-rate was')
    print('  high, the original score was inflated by duplicate leakage.')
    print('  If macro-F1 HOLDS (e.g. BoT-IoT) despite twin-rate dropping to 0,')
    print('  the score is NOT duplicate leakage — for BoT-IoT it is trivial class')
    print('  separability (99.97% attack traffic), a separate benchmark weakness.')
    print('\n  Exact-duplicate grouping removes DUPLICATE leakage only. It does not')
    print('  address session/host/temporal leakage, so do not claim "leakage-free".')


if __name__ == '__main__':
    main()
