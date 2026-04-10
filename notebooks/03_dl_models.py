#!/usr/bin/env python
# coding: utf-8

# # Notebook 3 — Deep Learning Models (1D-CNN & LSTM)
# 
# **Paper:** Building Realistic IoT Intrusion Detection Datasets: From Benchmark Limitations to Design Guidelines  
# **Authors:** Ifrah Sanober, Roohie Naaz Mir — NIT Srinagar
# 
# **Prerequisites:** Run `01_dataset_exploration.ipynb` first.
# 
# **Recommended:** Run this notebook on the HPC via SSH + screen/tmux.
# 
# This notebook trains and evaluates:
# - **1D-CNN** — treats feature vector as a 1D sequence
# - **LSTM** — treats feature vector as a timestep sequence
# 
# Both use class-weighted training, early stopping, and learning rate scheduling.

# ## 0. Imports & Configuration

# In[1]:


import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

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

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

warnings.filterwarnings('ignore')
plt.rcParams.update({'font.family': 'serif', 'font.size': 11, 'figure.dpi': 120})

RANDOM_STATE = 42
BATCH_SIZE   = 2048
MAX_EPOCHS   = 50
PATIENCE     = 5

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

PROCESSED_DIR = Path('./processed')
RESULTS_DIR   = Path('./results')
FIGURES_DIR   = Path('./figures')
for d in [RESULTS_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DATASET_ORDER = ['NSL-KDD', 'UNSW-NB15', 'CIC-IDS2017', 'BoT-IoT', 'ToN-IoT']

# GPU check
gpus = tf.config.list_physical_devices('GPU')
print(f'TensorFlow version : {tf.__version__}')
print(f'GPUs available     : {len(gpus)} — {gpus}')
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
        print(f'  [SKIP] {ds} — not found. Run notebook 01 first.')


# ## 2. Model Architectures

# In[3]:


def build_cnn(input_dim, n_classes):
    """1D-CNN for tabular IDS features — features treated as a 1D sequence."""
    inputs = keras.Input(shape=(input_dim, 1), name='input')
    x = layers.Conv1D(64, kernel_size=3, activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Conv1D(128, kernel_size=3, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    if n_classes == 2:
        out  = layers.Dense(1, activation='sigmoid')(x)
        loss = 'binary_crossentropy'
    else:
        out  = layers.Dense(n_classes, activation='softmax')(x)
        loss = 'sparse_categorical_crossentropy'
    model = keras.Model(inputs, out, name='1D_CNN')
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=loss, metrics=['accuracy'])
    return model


def build_lstm(input_dim, n_classes):
    """LSTM — features treated as a timestep sequence."""
    inputs = keras.Input(shape=(input_dim, 1), name='input')
    x = layers.LSTM(128, return_sequences=True)(inputs)
    x = layers.Dropout(0.3)(x)
    x = layers.LSTM(64, return_sequences=False)(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation='relu')(x)
    if n_classes == 2:
        out  = layers.Dense(1, activation='sigmoid')(x)
        loss = 'binary_crossentropy'
    else:
        out  = layers.Dense(n_classes, activation='softmax')(x)
        loss = 'sparse_categorical_crossentropy'
    model = keras.Model(inputs, out, name='LSTM')
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=loss, metrics=['accuracy'])
    return model


# Quick architecture preview on a dummy dataset
_demo_dim = 80
_demo_cls = 5
print('=== 1D-CNN Architecture ===')
build_cnn(_demo_dim, _demo_cls).summary()
print('\n=== LSTM Architecture ===')
build_lstm(_demo_dim, _demo_cls).summary()


# ## 3. Training Loop

# In[7]:


def collect_metrics(y_true, y_pred, class_names, dataset, model_name, train_time, history_dict):
    labels_in_test = sorted(set(y_true) | set(y_pred))
    active_names   = [class_names[i] for i in labels_in_test]
    all_labels     = list(range(len(class_names)))
    missing_idxs   = [i for i in all_labels if i not in labels_in_test]
    if missing_idxs:
        print(f'    [INFO] Classes absent from test split (F1=0): {[class_names[i] for i in missing_idxs]}')
    report = classification_report(
        y_true, y_pred,
        labels=labels_in_test,
        target_names=active_names,
        output_dict=True, zero_division=0
    )
    for i in missing_idxs:
        report[class_names[i]] = {'precision': 0.0, 'recall': 0.0,
                                   'f1-score': 0.0, 'support': 0}
    return {
        'dataset'         : dataset,
        'model'           : model_name,
        'train_time_s'    : round(train_time, 2),
        'accuracy'        : round(accuracy_score(y_true, y_pred), 4),
        'macro_f1'        : round(f1_score(y_true, y_pred, average='macro',    zero_division=0), 4),
        'weighted_f1'     : round(f1_score(y_true, y_pred, average='weighted', zero_division=0), 4),
        'macro_prec'      : round(precision_score(y_true, y_pred, average='macro',    zero_division=0), 4),
        'macro_rec'       : round(recall_score(y_true, y_pred,    average='macro',    zero_division=0), 4),
        'per_class'       : report,
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=labels_in_test).tolist(),
        'class_names'     : class_names,
        'active_classes'  : active_names,
        'missing_classes' : [class_names[i] for i in missing_idxs],
        'history'         : history_dict,
    }


def train_dl_model(model, model_name, ds_name, data, results_dir):
    X_train = data['X_train'][:, :, np.newaxis]   # reshape for Conv1D/LSTM
    X_test  = data['X_test'][:,  :, np.newaxis]
    y_train = data['y_train']
    y_test  = data['y_test']
    n_classes   = data['n_classes']
    class_names = data['class_names']

    # Class weights for imbalance
    cw_arr = compute_class_weight('balanced',
                                   classes=np.arange(n_classes),
                                   y=y_train)
    class_weights = dict(enumerate(cw_arr))

    save_name = f"{model_name}_{ds_name.replace('-','_')}"
    cb_list = [
        callbacks.EarlyStopping(
            monitor='val_loss', patience=PATIENCE,
            restore_best_weights=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=3, verbose=1
        ),
        callbacks.ModelCheckpoint(
            filepath=str(results_dir / f'{save_name}.keras'),
            save_best_only=True, monitor='val_loss', verbose=0
        ),
    ]

    t0 = time.time()
    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=cb_list,
        verbose=1,
    )
    train_time = time.time() - t0

    raw_pred = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    y_pred   = (raw_pred.squeeze() >= 0.5).astype(int) if n_classes == 2 \
               else np.argmax(raw_pred, axis=1)

    history_dict = {
        'loss'      : history.history['loss'],
        'val_loss'  : history.history['val_loss'],
        'epochs_run': len(history.history['loss']),
    }

    return collect_metrics(
        y_test, y_pred, class_names,
        ds_name, model_name, train_time, history_dict
    )

print('Training utilities defined.')


# ## 4. Run 1D-CNN

# In[9]:


cnn_metrics_all = []

for ds_name, data in datasets.items():
    print(f'\n{"="*55}')
    print(f'  1D-CNN → {ds_name}')
    print(f'{"="*55}')
    keras.backend.clear_session()
    np.random.seed(RANDOM_STATE); tf.random.set_seed(RANDOM_STATE)

    model   = build_cnn(data['X_train'].shape[1], data['n_classes'])
    metrics = train_dl_model(model, 'CNN', ds_name, data, RESULTS_DIR)
    cnn_metrics_all.append(metrics)

    print(f'\n  Accuracy = {metrics["accuracy"]} | Macro-F1 = {metrics["macro_f1"]} | '
          f'Epochs = {metrics["history"]["epochs_run"]} | Time = {metrics["train_time_s"]:.1f}s')

print('\n✓ CNN complete.')


# ## 5. Run LSTM

# In[11]:


lstm_metrics_all = []

for ds_name, data in datasets.items():
    print(f'\n{"="*55}')
    print(f'  LSTM → {ds_name}')
    print(f'{"="*55}')
    keras.backend.clear_session()
    np.random.seed(RANDOM_STATE); tf.random.set_seed(RANDOM_STATE)

    model   = build_lstm(data['X_train'].shape[1], data['n_classes'])
    metrics = train_dl_model(model, 'LSTM', ds_name, data, RESULTS_DIR)
    lstm_metrics_all.append(metrics)

    print(f'\n  Accuracy = {metrics["accuracy"]} | Macro-F1 = {metrics["macro_f1"]} | '
          f'Epochs = {metrics["history"]["epochs_run"]} | Time = {metrics["train_time_s"]:.1f}s')

print('\n✓ LSTM complete.')


# ## 6. Training Curve Plots

# In[13]:


def plot_training_curves(metrics, figures_dir):
    h   = metrics['history']
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(h['loss'],     label='Train Loss', linewidth=1.5)
    ax.plot(h['val_loss'], label='Val Loss',   linewidth=1.5, linestyle='--')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(f"Training Curves — {metrics['model']} on {metrics['dataset']}")
    ax.legend()
    plt.tight_layout()
    out = figures_dir / f"curves_{metrics['model']}_{metrics['dataset'].replace('-','_')}.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

for m in cnn_metrics_all + lstm_metrics_all:
    plot_training_curves(m, FIGURES_DIR)


# ## 7. Confusion Matrices

# In[15]:


def plot_confusion_matrix(metrics, figures_dir):
    cm    = np.array(metrics['confusion_matrix'])
    names = [n[:14] for n in metrics['class_names']]
    sz    = max(6, len(names))
    fig, ax = plt.subplots(figsize=(sz, sz - 1))
    sns.heatmap(cm, annot=(len(names) <= 12), fmt='d',
                cmap='Blues', xticklabels=names, yticklabels=names, ax=ax)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    ax.set_title(f"Confusion Matrix — {metrics['model']} on {metrics['dataset']}")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    out = figures_dir / f"cm_{metrics['model']}_{metrics['dataset'].replace('-','_')}.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show(); plt.close()

for m in cnn_metrics_all + lstm_metrics_all:
    plot_confusion_matrix(m, FIGURES_DIR)


# ## 8. Save Results

# In[16]:


all_dl_metrics = cnn_metrics_all + lstm_metrics_all

with open(RESULTS_DIR / 'full_metrics_dl.json', 'w') as f:
    json.dump(all_dl_metrics, f, indent=2)

summary_rows = [{
    'dataset'     : m['dataset'],
    'model'       : m['model'],
    'accuracy'    : m['accuracy'],
    'macro_f1'    : m['macro_f1'],
    'weighted_f1' : m['weighted_f1'],
    'macro_prec'  : m['macro_prec'],
    'macro_rec'   : m['macro_rec'],
    'train_time_s': m['train_time_s'],
    'epochs_run'  : m['history']['epochs_run'],
} for m in all_dl_metrics]

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(RESULTS_DIR / 'summary_dl.csv', index=False)

print('Results saved.')
print(summary_df)

print('\n' + '='*55)
print('  NOTEBOOK 3 COMPLETE')
print('='*55)
print('  Next: Run 04_results_analysis.ipynb')

