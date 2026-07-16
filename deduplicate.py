"""
Pilot Dataset Deduplication & Diagnosis
========================================
Diagnoses the duplicate-flow problem and produces a cleaned dataset.

The raw pilot dataset contains a high proportion of exact-duplicate flows,
primarily from repetitive benign IoT telemetry (identical MQTT keepalives,
CoAP GETs, sensor publishes). These duplicates:
  - Inflate the BENIGN class artificially
  - Appear in both train and test splits
  - Collapse class separability

This script quantifies duplicates per class and produces a deduplicated
dataset for model evaluation.
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

# Feature columns used for duplicate detection (exclude identifiers/labels)
ID_COLS = [
    'id', 'expiration_id', 'src_ip', 'dst_ip', 'src_mac', 'dst_mac',
    'src_oui', 'dst_oui', 'src_port', 'dst_port', 'vlan_id', 'tunnel_id',
    'bidirectional_first_seen_ms', 'bidirectional_last_seen_ms',
    'src2dst_first_seen_ms', 'src2dst_last_seen_ms',
    'dst2src_first_seen_ms', 'dst2src_last_seen_ms',
    'application_name', 'application_category_name',
    'application_is_guessed', 'application_confidence',
    'requested_server_name', 'client_fingerprint',
    'server_fingerprint', 'user_agent', 'content_type',
    'Label', 'ATT&CK', 'is_attack',
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input',  default='pilot_dataset.csv')
    ap.add_argument('--output', default='pilot_dataset_dedup.csv')
    args = ap.parse_args()

    df = pd.read_csv(args.input, low_memory=False)
    print(f'Original dataset: {df.shape}')
    print(f'\nOriginal class distribution:')
    print(df['Label'].value_counts())

    # Feature columns for dedup (everything except identifiers/labels)
    feature_cols = [c for c in df.columns if c not in ID_COLS]
    print(f'\nUsing {len(feature_cols)} feature columns for duplicate detection')

    # ── Duplicate analysis per class ───────────────────────────
    print('\n' + '=' * 60)
    print('  DUPLICATE ANALYSIS PER CLASS')
    print('=' * 60)
    print(f'{"Class":<15} {"Total":>8} {"Unique":>8} {"Dupes":>8} {"Dup%":>7}')
    print('-' * 50)

    for label in df['Label'].value_counts().index:
        sub = df[df['Label'] == label]
        unique = sub.drop_duplicates(subset=feature_cols)
        n_total  = len(sub)
        n_unique = len(unique)
        n_dupes  = n_total - n_unique
        dup_pct  = 100 * n_dupes / n_total if n_total else 0
        print(f'{label:<15} {n_total:>8,} {n_unique:>8,} '
              f'{n_dupes:>8,} {dup_pct:>6.1f}%')

    # ── Deduplicate (keep first occurrence per class) ──────────
    # Dedup within each label group so we don't cross-contaminate
    dedup_parts = []
    for label in df['Label'].unique():
        sub = df[df['Label'] == label]
        sub_dedup = sub.drop_duplicates(subset=feature_cols, keep='first')
        dedup_parts.append(sub_dedup)

    df_dedup = pd.concat(dedup_parts, ignore_index=True)

    print('\n' + '=' * 60)
    print('  DEDUPLICATED DATASET')
    print('=' * 60)
    print(f'Before: {len(df):,} flows')
    print(f'After:  {len(df_dedup):,} flows')
    print(f'Removed: {len(df) - len(df_dedup):,} duplicate flows '
          f'({100*(len(df)-len(df_dedup))/len(df):.1f}%)')
    print(f'\nDeduplicated class distribution:')
    print(df_dedup['Label'].value_counts())

    # Check remaining class sizes against 500 threshold
    print('\n' + '=' * 60)
    print('  THRESHOLD CHECK (>=500 samples per class)')
    print('=' * 60)
    counts = df_dedup['Label'].value_counts()
    for label, count in counts.items():
        status = 'OK' if count >= 500 else 'BELOW 500'
        print(f'  {label:<15} {count:>8,}  {status}')

    df_dedup.to_csv(args.output, index=False)
    print(f'\nSaved deduplicated dataset to: {args.output}')


if __name__ == '__main__':
    main()
