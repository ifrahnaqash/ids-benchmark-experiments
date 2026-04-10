#!/usr/bin/env python
# coding: utf-8

# # Notebook 1 — Dataset Loading & Exploration
# 
# **Paper:** Building Realistic IoT Intrusion Detection Datasets: From Benchmark Limitations to Design Guidelines  
# **Authors:** Ifrah Sanober, Roohie Naaz Mir — NIT Srinagar
# 
# This notebook documents the structural analysis of five IDS benchmark datasets:
# - NSL-KDD
# - UNSW-NB15
# - CIC-IDS2017
# - BoT-IoT
# - ToN-IoT
# 
# It produces:
# 1. Dataset structural profiles (features, classes, size)
# 2. Class distribution / imbalance plots
# 3. Processed train/test splits saved for downstream notebooks

# ## 0. Imports & Configuration

# In[1]:


import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib

warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'figure.dpi': 120,
})

RANDOM_STATE = 42
TEST_SIZE    = 0.2

# ── EDIT THESE PATHS ──────────────────────────────────────────────────────────
DATA_DIR      = Path('./data')          # root folder containing dataset subfolders
PROCESSED_DIR = Path('./processed')     # where cleaned splits will be saved
FIGURES_DIR   = Path('./figures')
# ──────────────────────────────────────────────────────────────────────────────

for d in [PROCESSED_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

print('Directories ready.')
print(f'  Data      : {DATA_DIR.resolve()}')
print(f'  Processed : {PROCESSED_DIR.resolve()}')
print(f'  Figures   : {FIGURES_DIR.resolve()}')


# ## 1. Dataset Configuration
# 
# > **If your CSV files have different column names or paths, edit the `DATASETS` dict below.**

# In[5]:


DATASETS = {
    'NSL-KDD': {
        'train'       : '/home/scratch-scholars/Ifrah-CSE/NSL-KDD/NSL-KDD1.csv',
        'test'        : None,
        'label_col'   : 'attack_map',
        'drop_cols'   : ['level', 'attack'],
        'sample_limit': None,
        # NSL-KDD note: if your file has no header, set has_header=False
        'has_header'  : True,
    },
    'UNSW-NB15': {
        'train'       : '/home/scratch-scholars/Ifrah-CSE/UNSW-NB15/UNSW_NB15_training-set.csv',
        'test'        : '/home/scratch-scholars/Ifrah-CSE/UNSW-NB15/UNSW_NB15_testing-set.csv',
        'label_col'   : 'attack_cat',
        'drop_cols'   : ['id', 'label'],
        'sample_limit': None,
        'has_header'  : True,
    },
    'CIC-IDS2017': {
        # Merge daily CSVs first — see README for the one-liner
        'train'       : '/home/scratch-scholars/Ifrah-CSE/CICIDS2017/combined_file.csv',
        'test'        : None,
        'label_col'   : ' Label',
        'drop_cols'   : [],
        'sample_limit': None,
        'has_header'  : True,
    },
    'BoT-IoT': {
        'train'       : '/home/scratch-scholars/Ifrah-CSE/BOT-IOT/BoT-IoT.csv',
        'test'        : None,
        'label_col'   : 'category',
        'drop_cols'   : ['pkSeqID', 'flgs_number', 'proto_number', 'attack', 'subcategory', 'saddr', 'daddr', 'stime', 'ltime', 'flgs', 'proto', 'state'],
        'sample_limit': None,
        'has_header'  : True,
    },
    'ToN-IoT': {
        'train'       : '/home/scratch-scholars/Ifrah-CSE/TON-IOT/train_test_network.csv',
        'test'        : None,
        'label_col'   : 'type',
        'drop_cols'   : ['label', 'src_ip', 'dst_ip'],
        'sample_limit': None,
        'has_header'  : True,
    },
}

print(f'Configured {len(DATASETS)} datasets: {list(DATASETS.keys())}')


# ## 2. Load & Preprocess Each Dataset

# In[7]:


def load_and_preprocess(name, cfg, data_dir):
    """
    Load a dataset, clean it, encode labels, scale features,
    and return train/test splits.
    """
    train_path = data_dir / cfg['train']
    df_train = pd.read_csv(train_path, low_memory=False)
    print(f'  Loaded train: {df_train.shape}')

    if cfg['test'] is not None:
        df_test = pd.read_csv(data_dir / cfg['test'], low_memory=False)
        print(f'  Loaded test:  {df_test.shape}')
        df = pd.concat([df_train, df_test], ignore_index=True)
        predefined_split = True
        n_train = len(df_train)
    else:
        df = df_train
        predefined_split = False
        n_train = None

    # Sample cap
    if cfg['sample_limit'] and len(df) > cfg['sample_limit']:
        df = df.sample(n=cfg['sample_limit'], random_state=RANDOM_STATE)
        print(f'  Sampled to {len(df):,} rows')
        predefined_split = False

    # Strip whitespace from columns (CIC-IDS2017 quirk)
    df.columns = df.columns.str.strip()
    label_col  = cfg['label_col'].strip()

    # Drop unwanted columns
    drop = [c for c in cfg['drop_cols'] if c in df.columns]
    df.drop(columns=drop, inplace=True)

    # Encode labels
    le = LabelEncoder()
    df[label_col] = le.fit_transform(df[label_col].astype(str).str.strip())
    class_names   = list(le.classes_)
    n_classes     = len(class_names)

    y = df[label_col].values
    X = df.drop(columns=[label_col]).select_dtypes(include=[np.number])

    # Clean infinities and NaNs
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.fillna(X.median(), inplace=True)

    # Drop classes with fewer than 2 samples (cannot be stratified)
    # This can happen when sample_limit reduces a rare class to 1 instance.
    class_counts = pd.Series(y).value_counts()
    rare_classes  = class_counts[class_counts < 2].index.tolist()
    if rare_classes:
        rare_names = [class_names[i] for i in rare_classes]
        print(f'  [WARN] Dropping {len(rare_classes)} class(es) with <2 samples '
              f'after sampling: {rare_names}')
        keep_mask   = ~pd.Series(y).isin(rare_classes).values
        X = X.iloc[keep_mask].reset_index(drop=True)
        y = y[keep_mask]
        # Re-encode labels to close gaps left by dropped classes
        le2         = LabelEncoder()
        y           = le2.fit_transform(y)
        # le2.classes_ contains the surviving integer codes from le.
        # inverse_transform maps them back to the original string names.
        class_names = list(le.inverse_transform(le2.classes_))
        n_classes   = len(class_names)

    # Split
    if predefined_split:
        X_train, X_test = X.iloc[:n_train].values, X.iloc[n_train:].values
        y_train, y_test = y[:n_train], y[n_train:]
    else:
        # Try stratified split; fall back to non-stratified if any class is
        # still too rare to guarantee at least one sample in each partition.
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X.values, y, test_size=TEST_SIZE,
                random_state=RANDOM_STATE, stratify=y
            )
        except ValueError as e:
            print(f'  [WARN] Stratified split failed ({e}). '
                  f'Falling back to random split.')
            X_train, X_test, y_train, y_test = train_test_split(
                X.values, y, test_size=TEST_SIZE,
                random_state=RANDOM_STATE, stratify=None
            )

    # Scale
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    feature_names = list(X.columns)

    return {
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'class_names'  : class_names,
        'n_classes'    : n_classes,
        'n_features'   : X_train.shape[1],
        'feature_names': feature_names,
        'scaler'       : scaler,
        'label_encoder': le,
        'total_samples': len(df),
    }


processed = {}
for ds_name, cfg in DATASETS.items():
    print(f'\n{"="*55}')
    print(f'  {ds_name}')
    print(f'{"="*55}')
    try:
        data = load_and_preprocess(ds_name, cfg, DATA_DIR)
        processed[ds_name] = data
        print(f'  Train shape : {data["X_train"].shape}')
        print(f'  Test shape  : {data["X_test"].shape}')
        print(f'  Classes     : {data["n_classes"]} → {data["class_names"]}')
    except Exception as e:
        print(f'  [ERROR] {e}')
        import traceback; traceback.print_exc()


# ## 3. Dataset Structural Profile Table
# 
# This produces **Table I** (or a supplementary table) for the paper.

# In[ ]:


profile_rows = []
for ds_name, data in processed.items():
    n_train = len(data['y_train'])
    n_test  = len(data['y_test'])
    profile_rows.append({
        'Dataset'      : ds_name,
        'Total Samples': f"{data['total_samples']:,}",
        'Train Samples': f"{n_train:,}",
        'Test Samples' : f"{n_test:,}",
        'Features'     : data['n_features'],
        'Classes'      : data['n_classes'],
        'Class Names'  : ', '.join(data['class_names'][:5]) +
                         ('...' if data['n_classes'] > 5 else ''),
    })

profile_df = pd.DataFrame(profile_rows)
print(profile_df)

profile_df.to_csv(FIGURES_DIR / 'dataset_profiles.csv', index=False)
print('Saved: dataset_profiles.csv')


# ## 4. Class Imbalance Analysis
# 
# Reproduces the class distribution analysis referenced in **Section III.B** of the paper.

# In[ ]:


def plot_class_distribution(y_train, class_names, dataset_name, ax, log_scale=True):
    counts = pd.Series(y_train).value_counts().sort_index()
    labels = [class_names[i] for i in counts.index]
    colors = plt.cm.tab20.colors[:len(labels)]
    ax.bar(range(len(labels)), counts.values, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_title(dataset_name)
    ax.set_ylabel('Count (log)' if log_scale else 'Count')
    if log_scale:
        ax.set_yscale('log')
    # Annotate imbalance ratio
    ir = counts.max() / counts.min()
    ax.text(0.98, 0.97, f'IR = {ir:.0f}:1',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=9, color='red',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))


n_ds = len(processed)
fig, axes = plt.subplots(1, n_ds, figsize=(5 * n_ds, 4))
if n_ds == 1: axes = [axes]

for ax, (ds_name, data) in zip(axes, processed.items()):
    plot_class_distribution(data['y_train'], data['class_names'], ds_name, ax)

fig.suptitle('Class Distribution Across IDS Benchmark Datasets\n'
             '(log scale — IR = Imbalance Ratio max:min)',
             fontsize=13, y=1.02)
plt.tight_layout()
out = FIGURES_DIR / 'fig_class_distribution.png'
plt.savefig(out, dpi=200, bbox_inches='tight')
plt.show()
print(f'Saved: {out}')


# In[ ]:


# Imbalance statistics table
imbalance_rows = []
for ds_name, data in processed.items():
    counts = pd.Series(data['y_train']).value_counts().sort_index()
    ir     = counts.max() / counts.min()
    majority_class = data['class_names'][counts.idxmax()]
    minority_class = data['class_names'][counts.idxmin()]
    imbalance_rows.append({
        'Dataset'             : ds_name,
        'Majority Class'      : majority_class,
        'Majority Count'      : f"{counts.max():,}",
        'Minority Class'      : minority_class,
        'Minority Count'      : f"{counts.min():,}",
        'Imbalance Ratio (IR)': f"{ir:.0f}:1",
    })

imbalance_df = pd.DataFrame(imbalance_rows)
print(imbalance_df)
imbalance_df.to_csv(FIGURES_DIR / 'imbalance_statistics.csv', index=False)
print('Saved: imbalance_statistics.csv')


# ## 5. Save Processed Splits for Downstream Notebooks
# 
# Saves `X_train`, `X_test`, `y_train`, `y_test` as compressed `.npz` files  
# so notebooks 02, 03, 04 don't need to repeat preprocessing.

# In[ ]:


import json

for ds_name, data in processed.items():
    save_name = ds_name.replace('-', '_').replace(' ', '_')
    np.savez_compressed(
        PROCESSED_DIR / f'{save_name}.npz',
        X_train=data['X_train'],
        X_test =data['X_test'],
        y_train=data['y_train'],
        y_test =data['y_test'],
    )
    meta = {
        'class_names'  : data['class_names'],
        'n_classes'    : data['n_classes'],
        'n_features'   : data['n_features'],
        'feature_names': data['feature_names'],
        'total_samples': data['total_samples'],
    }
    with open(PROCESSED_DIR / f'{save_name}_meta.json', 'w') as f:
        json.dump(meta, f, indent=2)

    joblib.dump(data['scaler'],       PROCESSED_DIR / f'{save_name}_scaler.pkl')
    joblib.dump(data['label_encoder'],PROCESSED_DIR / f'{save_name}_le.pkl')

    print(f'  Saved: {save_name}.npz + meta + scaler + label_encoder')

print('\nAll processed datasets saved.')


# ## 6. Summary
# 
# The table below summarises what was loaded and saved.

# In[ ]:


print('='*60)
print('  NOTEBOOK 1 COMPLETE')
print('='*60)
print(f'  Datasets processed : {list(processed.keys())}')
print(f'  Figures saved to   : {FIGURES_DIR.resolve()}')
print(f'  Splits saved to    : {PROCESSED_DIR.resolve()}')
print()
print('  Next: Run 02_ml_models.ipynb')

