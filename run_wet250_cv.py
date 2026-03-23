import argparse
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict

from data import make_holdout_cv_splits, load_data
from utils import resolve_torch_device, save_json


def ensure_split_plan(data_path, split_plan_path, holdout_size, n_folds, seed):
    if os.path.exists(split_plan_path):
        with open(split_plan_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    sequences, labels = load_data(data_path)
    plan = make_holdout_cv_splits(
        labels,
        holdout_size=holdout_size,
        n_splits=n_folds,
        random_state=seed,
    )
    os.makedirs(os.path.dirname(split_plan_path) or '.', exist_ok=True)
    save_json(plan, split_plan_path)

    summary_path = os.path.join(os.path.dirname(split_plan_path) or '.', 'split_summary.json')
    summary = {
        'data_path': os.path.abspath(data_path),
        'num_sequences': int(len(sequences)),
        'split_plan_path': os.path.abspath(split_plan_path),
        'holdout_size': float(holdout_size),
        'n_folds': int(n_folds),
        'seed': int(seed),
    }
    save_json(summary, summary_path)
    print("Created split plan:", split_plan_path)
    print("Saved split summary:", summary_path)
    return plan


def collect_rows(meta, key, topk_values):
    rows = meta.get(key, [])
    by_k = {}
    for row in rows:
        try:
            by_k[int(row.get('topk'))] = row
        except Exception:
            continue
    selected = []
    for k in topk_values:
        row = by_k.get(int(k))
        if row is not None:
            selected.append(row)
    return selected


def aggregate_metric(rows, metric):
    values = []
    for row in rows:
        value = row.get(metric)
        if value is None:
            continue
        try:
            value = float(value)
        except Exception:
            continue
        if value == value:
            values.append(value)
    if not values:
        return None
    mean = sum(values) / len(values)
    var = sum((x - mean) ** 2 for x in values) / len(values)
    return {
        'mean': mean,
        'std': var ** 0.5,
        'n': len(values),
    }


def print_table(title, summary_rows, topk_values):
    print(title)
    for k in topk_values:
        row = summary_rows.get(int(k))
        if not row:
            continue
        print(
            f"topk={k}",
            f"prec={row['precision']['mean']:.4f}±{row['precision']['std']:.4f}",
            f"rec={row['recall']['mean']:.4f}±{row['recall']['std']:.4f}",
            f"f1={row['f1']['mean']:.4f}±{row['f1']['std']:.4f}",
            f"mcc={row['mcc']['mean']:.4f}±{row['mcc']['std']:.4f}",
        )


def main(args, unknown_args):
    print("Using device:", args.device)
    plan = ensure_split_plan(
        args.data_path,
        args.split_plan_path,
        holdout_size=args.holdout_size,
        n_folds=args.n_folds,
        seed=args.seed,
    )

    topk_values = sorted(set(int(k) for k in args.report_topk))
    if args.shortlist_k not in topk_values:
        topk_values.append(int(args.shortlist_k))
        topk_values = sorted(set(topk_values))

    fold_dirs = []
    for fold_id in range(args.n_folds):
        fold_dir = os.path.join(args.out_dir, f'fold_{fold_id}')
        os.makedirs(fold_dir, exist_ok=True)
        fold_dirs.append(fold_dir)

        cmd = [
            sys.executable,
            'run_train.py',
            '--data_path', args.data_path,
            '--device', str(args.device),
            '--feature_cache', args.feature_cache,
            '--split_plan_path', args.split_plan_path,
            '--cv_fold', str(fold_id),
            '--out_dir', fold_dir,
            '--pooling_strategy', args.pooling_strategy,
            '--batch_size', str(args.batch_size),
            '--epochs', str(args.epochs),
            '--lr', str(args.lr),
            '--patience', str(args.patience),
            '--train_model', args.train_model,
            '--model_selection_metric', args.model_selection_metric,
            '--operating_mode', args.operating_mode,
            '--shortlist_k', str(args.shortlist_k),
            '--threshold_metric', args.threshold_metric,
            '--threshold_steps', str(args.threshold_steps),
            '--min_pred_pos', str(args.min_pred_pos),
            '--min_pred_pos_rate', str(args.min_pred_pos_rate),
            '--seed', str(args.seed),
            '--report_topk', *[str(k) for k in topk_values],
        ]
        if args.save_feature_cache:
            cmd.append('--save_feature_cache')
        if args.use_md_prior:
            cmd.extend([
                '--use_md_prior',
                '--md_prior_dir', args.md_prior_dir,
                '--md_batch_size', str(args.md_batch_size),
                '--md_alpha', str(args.md_alpha),
            ])
        cmd.extend(unknown_args)

        print(f"\n=== Fold {fold_id} / {args.n_folds - 1} ===")
        print(" ".join(cmd))
        result = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
        if result.returncode != 0:
            raise SystemExit(result.returncode)

    records = []
    cv_summary = defaultdict(lambda: defaultdict(list))
    holdout_summary = defaultdict(lambda: defaultdict(list))

    for fold_id, fold_dir in enumerate(fold_dirs):
        meta_path = os.path.join(fold_dir, 'meta.json')
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Missing meta.json for fold {fold_id}: {meta_path}")
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)

        for row in collect_rows(meta, 'val_topk_sweep', topk_values):
            k = int(row['topk'])
            records.append({
                'fold': fold_id,
                'split': 'val',
                'topk': k,
                **row,
            })
            for metric in ['precision', 'recall', 'f1', 'mcc', 'auroc', 'auprc', 'positive_rate_pred', 'positive_count_pred', 'score_cutoff']:
                cv_summary[k][metric].append(float(row.get(metric)) if row.get(metric) is not None else float('nan'))

        for row in collect_rows(meta, 'test_topk_sweep', topk_values):
            k = int(row['topk'])
            records.append({
                'fold': fold_id,
                'split': 'test',
                'topk': k,
                **row,
            })
            for metric in ['precision', 'recall', 'f1', 'mcc', 'auroc', 'auprc', 'positive_rate_pred', 'positive_count_pred', 'score_cutoff']:
                holdout_summary[k][metric].append(float(row.get(metric)) if row.get(metric) is not None else float('nan'))

    cv_agg = {}
    for k, metric_map in cv_summary.items():
        cv_agg[int(k)] = {metric: aggregate_metric([{'v': v} for v in vals], 'v') for metric, vals in metric_map.items()}

    holdout_agg = {}
    for k, metric_map in holdout_summary.items():
        holdout_agg[int(k)] = {metric: aggregate_metric([{'v': v} for v in vals], 'v') for metric, vals in metric_map.items()}

    def compact(summary_map):
        out = {}
        for k, metric_map in summary_map.items():
            out[str(k)] = {
                metric: stats for metric, stats in metric_map.items() if stats is not None
            }
        return out

    summary = {
        'data_path': os.path.abspath(args.data_path),
        'split_plan_path': os.path.abspath(args.split_plan_path),
        'holdout_size': float(args.holdout_size),
        'n_folds': int(args.n_folds),
        'seed': int(args.seed),
        'topk_values': topk_values,
        'cv_validation': compact(cv_agg),
        'holdout_test': compact(holdout_agg),
        'fold_dirs': fold_dirs,
        'args': {k: (str(v) if k == 'device' else v) for k, v in vars(args).items()},
    }

    os.makedirs(args.out_dir, exist_ok=True)
    save_json(summary, os.path.join(args.out_dir, 'cv_summary.json'))
    csv_path = os.path.join(args.out_dir, 'cv_summary_rows.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['fold', 'split', 'topk', 'score_cutoff', 'precision', 'recall', 'f1', 'mcc', 'auroc', 'auprc', 'positive_rate_pred', 'positive_count_pred'])
        writer.writeheader()
        for row in records:
            writer.writerow(row)

    print("\nSaved CV summary to", os.path.join(args.out_dir, 'cv_summary.json'))
    print("Saved per-fold rows to", csv_path)
    print_table("CV validation summary:", cv_agg, topk_values)
    print_table("Holdout test summary:", holdout_agg, topk_values)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='Summary_Seq_250+1000_all-metrics_20260319.xlsx')
    parser.add_argument('--split_plan_path', default=os.path.join('output', 'wet250_splits', 'split_plan.json'))
    parser.add_argument('--out_dir', default=os.path.join('output', 'wet250_cv'))
    parser.add_argument('--holdout_size', type=float, default=0.2)
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--feature_cache', default='output/seq_features_cache.npz')
    parser.add_argument('--save_feature_cache', action='store_true')
    parser.add_argument('--use_md_prior', action='store_true')
    parser.add_argument('--md_prior_dir', default='output/md_prior_v2')
    parser.add_argument('--md_batch_size', type=int, default=256)
    parser.add_argument('--md_alpha', type=float, default=0.10)
    parser.add_argument('--pooling_strategy', default='mean', choices=['mean', 'cls'])
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--train_model', type=str, default='deep', choices=['deep', 'logistic'])
    parser.add_argument('--model_selection_metric', type=str, default='auprc',
                        choices=['mcc', 'f1', 'precision', 'recall', 'auprc', 'auroc'])
    parser.add_argument('--operating_mode', type=str, default='topk', choices=['threshold', 'topk'])
    parser.add_argument('--threshold_metric', type=str, default='precision',
                        choices=['mcc', 'f1', 'precision', 'recall'])
    parser.add_argument('--shortlist_k', type=int, default=5)
    parser.add_argument('--report_topk', type=int, nargs='*', default=[3, 5, 10])
    parser.add_argument('--threshold_steps', type=int, default=200)
    parser.add_argument('--min_pred_pos', type=int, default=8)
    parser.add_argument('--min_pred_pos_rate', type=float, default=0.08)
    args, unknown_args = parser.parse_known_args()
    args.device = resolve_torch_device(args.device)
    main(args, unknown_args)
