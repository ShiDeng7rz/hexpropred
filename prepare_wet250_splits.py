import argparse
import os

import numpy as np

from data import make_holdout_cv_splits, load_data
from utils import resolve_torch_device, save_json


def summarize_split(y, indices):
    y = np.asarray(y, dtype=np.float32)
    idx = np.asarray(indices, dtype=np.int64)
    subset = y[idx]
    return {
        'size': int(len(idx)),
        'any_ph_positive_rate': float((subset.max(axis=1) > 0).mean()) if subset.size else float('nan'),
        'ph_positive_rates': {
            f'pH={5 + i}': float(subset[:, i].mean()) if subset.size else float('nan')
            for i in range(subset.shape[1])
        },
    }


def main(args):
    print("Using device:", args.device)
    sequences, labels = load_data(args.data_path)
    plan = make_holdout_cv_splits(
        labels,
        holdout_size=args.holdout_size,
        n_splits=args.n_splits,
        random_state=args.seed,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    save_json(plan, os.path.join(args.out_dir, 'split_plan.json'))

    trainval_summary = summarize_split(labels, plan['trainval_idx'])
    test_summary = summarize_split(labels, plan['test_idx'])
    fold_summaries = []
    for fold_id, fold in enumerate(plan['folds']):
        fold_summaries.append({
            'fold': int(fold_id),
            'train': summarize_split(labels, fold['train_idx']),
            'val': summarize_split(labels, fold['val_idx']),
        })

    summary = {
        'data_path': os.path.abspath(args.data_path),
        'num_sequences': int(len(sequences)),
        'trainval_summary': trainval_summary,
        'test_summary': test_summary,
        'fold_summaries': fold_summaries,
    }
    save_json(summary, os.path.join(args.out_dir, 'split_summary.json'))

    print("Saved split plan to", os.path.join(args.out_dir, 'split_plan.json'))
    print("Saved split summary to", os.path.join(args.out_dir, 'split_summary.json'))
    print("Train/val pool:", trainval_summary)
    print("Test pool:", test_summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='Summary_Seq_250+1000_all-metrics_20260319.xlsx')
    parser.add_argument('--out_dir', default=os.path.join('output', 'wet250_splits'))
    parser.add_argument('--holdout_size', type=float, default=0.2)
    parser.add_argument('--n_splits', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    args.device = resolve_torch_device(args.device)
    main(args)
