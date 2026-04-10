"""
Section III Figure Generator
==============================
Generates all four paper-ready figures for Section III from real experimental results.

Figures produced:
  fig1_dataset_properties.png   - Structural profile (samples, features, classes)
  fig2_class_imbalance.png      - Class distribution + accuracy-macro-F1 gap
  fig3_attack_coverage_heatmap.png - Per-class F1 heatmap across models (ATT&CK coverage proxy)
  fig4_performance.png          - Model comparison + dataset variance

Run from the directory containing your results/ folder:
    python generate_figures.py

Requirements: pip install matplotlib seaborn pandas numpy
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from pathlib import Path

# ── Output directory ──────────────────────────────────────────────────────────
OUT_DIR = Path('./paper_figures')
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── IEEE-style global settings ────────────────────────────────────────────────
plt.rcParams.update({
    'font.family'       : 'serif',
    'font.serif'        : ['Times New Roman', 'DejaVu Serif'],
    'font.size'         : 9,
    'axes.titlesize'    : 9,
    'axes.labelsize'    : 9,
    'xtick.labelsize'   : 8,
    'ytick.labelsize'   : 8,
    'legend.fontsize'   : 8,
    'figure.dpi'        : 300,
    'savefig.dpi'       : 300,
    'savefig.bbox'      : 'tight',
    'savefig.pad_inches': 0.05,
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
    'axes.grid'         : True,
    'grid.alpha'        : 0.3,
    'grid.linestyle'    : '--',
    'grid.linewidth'    : 0.5,
})

# ── Colour palette (IEEE-safe, grayscale-friendly) ────────────────────────────
MODEL_COLORS = {
    'RandomForest' : '#2166AC',
    'XGBoost'      : '#4DAC26',
    'CNN'          : '#D01C8B',
    'LSTM'         : '#E66101',
}
MODEL_HATCHES = {
    'RandomForest' : '',
    'XGBoost'      : '///',
    'CNN'          : '...',
    'LSTM'         : 'xxx',
}
MODEL_LABELS = {
    'RandomForest' : 'Random Forest',
    'XGBoost'      : 'XGBoost',
    'CNN'          : '1D-CNN',
    'LSTM'         : 'LSTM',
}
DATASET_ORDER = ['NSL-KDD', 'UNSW-NB15', 'CIC-IDS2017', 'BoT-IoT', 'ToN-IoT']
MODEL_ORDER   = ['RandomForest', 'XGBoost', 'CNN', 'LSTM']

# ── Hard-coded dataset structural properties ──────────────────────────────────
# (from dataset documentation + your preprocessing logs)
DATASET_PROPS = {
    'NSL-KDD'    : {'samples': 148517,  'features': 41,  'classes': 5,  'type': 'General'},
    'UNSW-NB15'  : {'samples': 257673,  'features': 49,  'classes': 10, 'type': 'General'},
    'CIC-IDS2017': {'samples': 2830743, 'features': 78,  'classes': 15, 'type': 'General'},
    'BoT-IoT'    : {'samples': 3668522, 'features': 43,  'classes': 5,  'type': 'IoT'},
    'ToN-IoT'    : {'samples': 461043,  'features': 44,  'classes': 10, 'type': 'IoT'},
}

# ── Load results ──────────────────────────────────────────────────────────────
def load_summary():
    fp = Path('./results/combined_summary.csv')
    if not fp.exists():
        fp = Path('./combined_summary.csv')
    df = pd.read_csv(fp)
    df['dataset'] = pd.Categorical(df['dataset'], categories=DATASET_ORDER, ordered=True)
    df['model']   = pd.Categorical(df['model'],   categories=MODEL_ORDER,   ordered=True)
    return df.sort_values(['dataset', 'model']).reset_index(drop=True)


def load_full_metrics():
    all_metrics = []
    for fname in ['full_metrics_ml.json', 'full_metrics_dl.json']:
        for base in ['./results/', './']:
            fp = Path(base + fname)
            if fp.exists():
                with open(fp) as f:
                    all_metrics.extend(json.load(f))
                break
    return all_metrics


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Dataset Structural Profile
# ══════════════════════════════════════════════════════════════════════════════
def make_fig1():
    datasets  = DATASET_ORDER
    samples   = [DATASET_PROPS[d]['samples']  for d in datasets]
    features  = [DATASET_PROPS[d]['features'] for d in datasets]
    classes   = [DATASET_PROPS[d]['classes']  for d in datasets]
    types     = [DATASET_PROPS[d]['type']     for d in datasets]

    iot_mask = [t == 'IoT' for t in types]
    colors   = ['#D73027' if m else '#4393C3' for m in iot_mask]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))

    # Panel A — sample count (log scale)
    ax = axes[0]
    bars = ax.bar(datasets, samples, color=colors, edgecolor='white', linewidth=0.5, zorder=3)
    ax.set_yscale('log')
    ax.set_ylabel('Sample Count (log scale)')
    ax.set_title('(a) Dataset Volume')
    ax.set_xticklabels(datasets, rotation=30, ha='right')
    for bar, val in zip(bars, samples):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.15,
                f'{val/1e6:.1f}M' if val >= 1e6 else f'{val/1e3:.0f}K',
                ha='center', va='bottom', fontsize=7)

    # Panel B — feature count
    ax = axes[1]
    bars = ax.bar(datasets, features, color=colors, edgecolor='white', linewidth=0.5, zorder=3)
    ax.set_ylabel('Number of Features')
    ax.set_title('(b) Feature Dimensionality')
    ax.set_xticklabels(datasets, rotation=30, ha='right')
    for bar, val in zip(bars, features):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(val), ha='center', va='bottom', fontsize=7)

    # Panel C — class count
    ax = axes[2]
    bars = ax.bar(datasets, classes, color=colors, edgecolor='white', linewidth=0.5, zorder=3)
    ax.set_ylabel('Number of Attack Classes')
    ax.set_title('(c) Attack Category Count')
    ax.set_xticklabels(datasets, rotation=30, ha='right')
    ax.set_yticks(range(0, 17, 2))
    for bar, val in zip(bars, classes):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                str(val), ha='center', va='bottom', fontsize=7)

    # Shared legend
    legend_patches = [
        mpatches.Patch(color='#4393C3', label='General-purpose'),
        mpatches.Patch(color='#D73027', label='IoT-specific'),
    ]
    fig.legend(handles=legend_patches, loc='lower center',
               ncol=2, bbox_to_anchor=(0.5, -0.04),
               frameon=False, fontsize=8)

    fig.suptitle('Structural Profiles of IDS Benchmark Datasets', fontsize=9, y=1.01)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    out = OUT_DIR / 'fig1_dataset_properties.png'
    plt.savefig(out)
    plt.close()
    print(f'Saved: {out}')


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Class Imbalance + Accuracy-F1 Gap
# ══════════════════════════════════════════════════════════════════════════════
def make_fig2(df, all_metrics):
    fig = plt.figure(figsize=(7.2, 5.0))
    gs  = GridSpec(2, 1, figure=fig, hspace=0.55)

    # ── Panel A: accuracy vs macro-F1 gap per dataset (avg across models) ─────
    ax1 = fig.add_subplot(gs[0])
    df['acc_f1_gap'] = df['accuracy'] - df['macro_f1']

    x     = np.arange(len(DATASET_ORDER))
    width = 0.18
    for i, model in enumerate(MODEL_ORDER):
        sub  = df[df['model'] == model].set_index('dataset').reindex(DATASET_ORDER)
        gaps = sub['acc_f1_gap'].fillna(0).values
        ax1.bar(x + i * width, gaps, width=width,
                label=MODEL_LABELS[model],
                color=MODEL_COLORS[model],
                hatch=MODEL_HATCHES[model],
                edgecolor='white', linewidth=0.4, zorder=3)

    ax1.set_xticks(x + 1.5 * width)
    ax1.set_xticklabels(DATASET_ORDER, rotation=0)
    ax1.set_ylabel('Accuracy − Macro F1')
    ax1.set_title('(a) Accuracy–Macro F1 Gap: Degree of Evaluation Distortion per Dataset')
    ax1.legend(ncol=4, loc='upper left', frameon=False)
    ax1.axhline(0.05, color='gray', linewidth=0.8, linestyle=':', zorder=2)
    ax1.text(4.6, 0.055, 'threshold\n(0.05)', fontsize=7, color='gray', va='bottom', ha='right')
    ax1.set_ylim(0, 0.72)

    # Annotate CIC-IDS2017 CNN — the most extreme case
    cic_cnn_idx = DATASET_ORDER.index('CIC-IDS2017')
    cnn_idx     = MODEL_ORDER.index('CNN')
    ax1.annotate('CNN: 0.629',
                 xy=(cic_cnn_idx + cnn_idx * width + width/2, 0.629),
                 xytext=(cic_cnn_idx + cnn_idx * width + width/2 + 0.5, 0.66),
                 fontsize=7, color=MODEL_COLORS['CNN'],
                 arrowprops=dict(arrowstyle='->', color=MODEL_COLORS['CNN'], lw=0.8))

    # ── Panel B: class-level imbalance for CIC-IDS2017 (most extreme) ─────────
    ax2 = fig.add_subplot(gs[1])

    # Pull class support from RF results (most complete per-class data)
    cic_rf = next((m for m in all_metrics
                   if m['dataset'] == 'CIC-IDS2017' and m['model'] == 'RandomForest'), None)
    if cic_rf:
        report  = cic_rf['per_class']
        classes = [k for k in report
                   if k not in ['accuracy', 'macro avg', 'weighted avg']]
        counts  = [report[c]['support'] for c in classes]

        # Sort by count descending
        sorted_pairs = sorted(zip(counts, classes), reverse=True)
        counts_s, classes_s = zip(*sorted_pairs)

        bar_colors = ['#D73027' if c < 1000 else '#4393C3' for c in counts_s]
        bars = ax2.barh(range(len(classes_s)), counts_s,
                        color=bar_colors, edgecolor='white', linewidth=0.4, zorder=3)
        ax2.set_yticks(range(len(classes_s)))
        ax2.set_yticklabels([c.replace('Web Attack \ufffd ', 'Web Atk ') for c in classes_s],
                            fontsize=7)
        ax2.set_xscale('log')
        ax2.set_xlabel('Sample Count (log scale)')
        ax2.set_title('(b) CIC-IDS2017 Class Distribution (most imbalanced corpus in study)')
        ax2.invert_yaxis()

        # Annotate minority classes
        for i, (cnt, cls) in enumerate(zip(counts_s, classes_s)):
            if cnt < 500:
                ax2.text(cnt * 1.5, i, f'{int(cnt)}', va='center', fontsize=6.5,
                         color='#D73027', fontweight='bold')

        legend_patches = [
            mpatches.Patch(color='#4393C3', label='Majority (≥1,000 samples)'),
            mpatches.Patch(color='#D73027', label='Minority (<1,000 samples)'),
        ]
        ax2.legend(handles=legend_patches, loc='lower right', frameon=False, fontsize=7)

    out = OUT_DIR / 'fig2_class_imbalance.png'
    plt.savefig(out)
    plt.close()
    print(f'Saved: {out}')


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Per-Class F1 Heatmap (ATT&CK coverage proxy)
# ══════════════════════════════════════════════════════════════════════════════
def make_fig3(all_metrics):
    # One heatmap per dataset, arranged 2×3 (5 datasets + 1 colorbar slot)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.8))
    axes_flat = axes.flatten()

    for idx, ds_name in enumerate(DATASET_ORDER):
        ax     = axes_flat[idx]
        subset = [m for m in all_metrics if m['dataset'] == ds_name]
        if not subset:
            ax.set_visible(False)
            continue

        rows = {}
        for m in subset:
            model  = m['model']
            report = m['per_class']
            rows[MODEL_LABELS[model]] = {
                cls: report[cls]['f1-score']
                for cls in report
                if cls not in ['accuracy', 'macro avg', 'weighted avg']
            }

        heat_df = pd.DataFrame(rows).T
        heat_df = heat_df.reindex(
            [MODEL_LABELS[m] for m in MODEL_ORDER if MODEL_LABELS[m] in heat_df.index]
        )

        # Shorten class names for readability
        heat_df.columns = [
            c.replace('Web Attack \ufffd ', 'WA-')
             .replace('DoS ', 'DoS-')
             .replace('backdoor', 'Backdoor')
             .replace('ransomware', 'Ransom')
             .replace('scanning', 'Scan')
             .replace('injection', 'Inject')
             .replace('password', 'Passwd')
             .replace('normal', 'Normal')
            for c in heat_df.columns
        ]

        sns.heatmap(
            heat_df,
            ax=ax,
            annot=True,
            fmt='.2f',
            annot_kws={'size': 5.5},
            cmap='RdYlGn',
            vmin=0, vmax=1,
            linewidths=0.3,
            linecolor='white',
            cbar=(idx == 4),
            cbar_ax=axes_flat[5] if idx == 4 else None,
            cbar_kws={'label': 'F1-Score', 'shrink': 0.8} if idx == 4 else {},
        )
        ax.set_title(f'({chr(97+idx)}) {ds_name}', fontsize=8, pad=4)
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.tick_params(axis='x', labelsize=6, rotation=40)
        ax.tick_params(axis='y', labelsize=7, rotation=0)

    # Hide unused subplot (slot 5 used for colorbar)
    if len(DATASET_ORDER) < 6:
        axes_flat[5].set_visible(False)

    fig.suptitle('Per-Class F1-Score Across Models and Datasets\n'
                 '(red = poor detection, green = strong detection)',
                 fontsize=9, y=1.01)
    plt.tight_layout()
    out = OUT_DIR / 'fig3_attack_coverage_heatmap.png'
    plt.savefig(out)
    plt.close()
    print(f'Saved: {out}')


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Model Comparison + Dataset Variance
# ══════════════════════════════════════════════════════════════════════════════
def make_fig4(df):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))

    # ── Panel A: grouped bar — macro-F1 for all model×dataset combinations ────
    ax = axes[0]
    x     = np.arange(len(DATASET_ORDER))
    width = 0.18

    for i, model in enumerate(MODEL_ORDER):
        sub    = df[df['model'] == model].set_index('dataset').reindex(DATASET_ORDER)
        values = sub['macro_f1'].fillna(0).values
        ax.bar(x + i * width, values, width=width,
               label=MODEL_LABELS[model],
               color=MODEL_COLORS[model],
               hatch=MODEL_HATCHES[model],
               edgecolor='white', linewidth=0.4, zorder=3)

    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(DATASET_ORDER, rotation=25, ha='right')
    ax.set_ylabel('Macro F1-Score')
    ax.set_ylim(0, 1.12)
    ax.set_title('(a) Macro F1: All Models × Datasets')
    ax.legend(ncol=2, frameon=False, loc='upper right')
    ax.axhline(0.5, color='gray', linewidth=0.6, linestyle=':', zorder=2)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    # ── Panel B: dataset variance — mean±std per model, with min/max markers ──
    ax = axes[1]
    stats = (
        df.groupby('model', observed=True)['macro_f1']
        .agg(['mean', 'std', 'min', 'max'])
        .reindex(MODEL_ORDER)
    )
    x2 = np.arange(len(MODEL_ORDER))

    bars = ax.bar(
        x2, stats['mean'],
        yerr=stats['std'],
        capsize=4,
        color=[MODEL_COLORS[m] for m in MODEL_ORDER],
        edgecolor='white', linewidth=0.4,
        error_kw={'elinewidth': 1.0, 'ecolor': 'black', 'capthick': 1.0},
        zorder=3,
    )
    ax.scatter(x2, stats['min'], marker='v', color='black',
               zorder=5, s=25, label='Min / Max')
    ax.scatter(x2, stats['max'], marker='^', color='black',
               zorder=5, s=25)

    # Value labels on bars
    for bar, mean_val in zip(bars, stats['mean']):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + stats['std'].iloc[list(stats['mean']).index(mean_val)] + 0.02,
                f'{mean_val:.3f}', ha='center', va='bottom', fontsize=7)

    ax.set_xticks(x2)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], rotation=15, ha='right')
    ax.set_ylabel('Macro F1-Score')
    ax.set_ylim(0, 1.18)
    ax.set_title('(b) Dataset-Driven Variance per Model\n(bar = mean ± std; ▲▼ = max/min)')
    ax.legend(frameon=False, loc='upper right', fontsize=7)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    plt.tight_layout()
    out = OUT_DIR / 'fig4_performance.png'
    plt.savefig(out)
    plt.close()
    print(f'Saved: {out}')


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print('Loading results...')
    df          = load_summary()
    all_metrics = load_full_metrics()

    print(f'  Loaded {len(df)} summary rows and {len(all_metrics)} detailed metric records.')
    print()

    print('Generating Figure 1 — Dataset Structural Profile...')
    make_fig1()

    print('Generating Figure 2 — Class Imbalance + Accuracy-F1 Gap...')
    make_fig2(df, all_metrics)

    print('Generating Figure 3 — Per-Class F1 Heatmap...')
    make_fig3(all_metrics)

    print('Generating Figure 4 — Model Comparison + Variance...')
    make_fig4(df)

    print()
    print('All figures saved to:', OUT_DIR.resolve())
    print()
    print('Files generated:')
    for f in sorted(OUT_DIR.iterdir()):
        size_kb = f.stat().st_size / 1024
        print(f'  {f.name:45s} {size_kb:6.1f} KB')
