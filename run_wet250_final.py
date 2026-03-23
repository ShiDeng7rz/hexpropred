import argparse
import csv
import json
import os
import subprocess
import sys
from statistics import median

from run_wet250_cv import ensure_split_plan
from utils import resolve_torch_device, save_json


def _read_meta(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _find_sweep_row(rows, threshold, tol=1e-6):
    if not rows:
        return None
    best_row = None
    best_diff = None
    for row in rows:
        try:
            row_threshold = float(row.get('threshold'))
        except Exception:
            continue
        diff = abs(row_threshold - float(threshold))
        if best_diff is None or diff < best_diff:
            best_diff = diff
            best_row = row
    if best_row is None or best_diff is None or best_diff > tol:
        return None
    return best_row


def _stats(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return {}
    values_sorted = sorted(values)
    n = len(values_sorted)
    mean = sum(values_sorted) / n
    var = sum((v - mean) ** 2 for v in values_sorted) / n
    q25 = values_sorted[int(0.25 * (n - 1))]
    q50 = median(values_sorted)
    q75 = values_sorted[int(0.75 * (n - 1))]
    return {
        'n': n,
        'mean': mean,
        'std': var ** 0.5,
        'min': values_sorted[0],
        'q25': q25,
        'median': q50,
        'q75': q75,
        'max': values_sorted[-1],
    }


def _print_threshold_stats(title, fold_rows, summary):
    print(title)
    for row in fold_rows:
        print(
            f"fold={row['fold']}",
            f"threshold={row['threshold']:.4f}",
            f"val_prec={row.get('val_precision', float('nan')):.4f}",
            f"val_rec={row.get('val_recall', float('nan')):.4f}",
            f"val_f1={row.get('val_f1', float('nan')):.4f}",
            f"val_mcc={row.get('val_mcc', float('nan')):.4f}",
        )
    if summary:
        print(
            f"threshold_mean={summary['mean']:.4f}",
            f"threshold_std={summary['std']:.4f}",
            f"threshold_median={summary['median']:.4f}",
            f"threshold_q25={summary['q25']:.4f}",
            f"threshold_q75={summary['q75']:.4f}",
        )


def _run_command(cmd, cwd):
    print(" ".join(cmd))
    result = subprocess.run(cmd, cwd=cwd)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def main(args, unknown_args):
    project_dir = os.path.dirname(os.path.abspath(__file__))
    print("Using device:", args.device)

    split_plan = ensure_split_plan(
        args.data_path,
        args.split_plan_path,
        holdout_size=args.holdout_size,
        n_folds=args.n_folds,
        seed=args.seed,
    )

    cv_root = os.path.join(args.out_dir, 'cv_threshold')
    final_root = os.path.join(args.out_dir, 'final_model')
    os.makedirs(cv_root, exist_ok=True)
    os.makedirs(final_root, exist_ok=True)

    fold_rows = []
    selected_thresholds = []
    for fold_id in range(args.n_folds):
        fold_dir = os.path.join(cv_root, f'fold_{fold_id}')
        os.makedirs(fold_dir, exist_ok=True)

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
            '--operating_mode', 'threshold',
            '--threshold_metric', args.threshold_metric,
            '--threshold_steps', str(args.threshold_steps),
            '--min_pred_pos', str(args.min_pred_pos),
            '--min_pred_pos_rate', str(args.min_pred_pos_rate),
            '--seed', str(args.seed),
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

        print(f"\n=== CV fold {fold_id + 1}/{args.n_folds} ===")
        _run_command(cmd, cwd=project_dir)

        meta = _read_meta(os.path.join(fold_dir, 'meta.json'))
        threshold = float(meta.get('threshold', 0.5))
        val_row = _find_sweep_row(meta.get('val_threshold_sweep', []), threshold)
        fold_entry = {
            'fold': fold_id,
            'threshold': threshold,
            'val_precision': None if val_row is None else float(val_row.get('precision', float('nan'))),
            'val_recall': None if val_row is None else float(val_row.get('recall', float('nan'))),
            'val_f1': None if val_row is None else float(val_row.get('f1', float('nan'))),
            'val_mcc': None if val_row is None else float(val_row.get('mcc', float('nan'))),
            'val_auprc': None if val_row is None else float(val_row.get('auprc', float('nan'))),
            'val_pred_pos': None if val_row is None else int(val_row.get('positive_count_pred', 0)),
        }
        fold_rows.append(fold_entry)
        selected_thresholds.append(threshold)

    threshold_summary = _stats(selected_thresholds)
    if not threshold_summary:
        raise RuntimeError("未能从 CV folds 中收集到阈值。")
    final_threshold = float(threshold_summary['median'])

    summary = {
        'data_path': os.path.abspath(args.data_path),
        'split_plan_path': os.path.abspath(args.split_plan_path),
        'holdout_size': float(args.holdout_size),
        'n_folds': int(args.n_folds),
        'seed': int(args.seed),
        'threshold_metric': args.threshold_metric,
        'model_selection_metric': args.model_selection_metric,
        'selected_thresholds': [float(v) for v in selected_thresholds],
        'threshold_summary': threshold_summary,
        'final_threshold': final_threshold,
        'fold_rows': fold_rows,
        'args': {k: (str(v) if k == 'device' else v) for k, v in vars(args).items()},
    }

    os.makedirs(args.out_dir, exist_ok=True)
    save_json(summary, os.path.join(args.out_dir, 'threshold_cv_summary.json'))
    csv_path = os.path.join(args.out_dir, 'threshold_cv_rows.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['fold', 'threshold', 'val_precision', 'val_recall', 'val_f1', 'val_mcc', 'val_auprc', 'val_pred_pos'],
        )
        writer.writeheader()
        for row in fold_rows:
            writer.writerow(row)

    _print_threshold_stats("CV threshold summary:", fold_rows, threshold_summary)
    print(f"\nFinal threshold (median of folds) = {final_threshold:.4f}")

    final_cmd = [
        sys.executable,
        'run_train.py',
        '--data_path', args.data_path,
        '--device', str(args.device),
        '--feature_cache', args.feature_cache,
        '--split_plan_path', args.split_plan_path,
        '--out_dir', final_root,
        '--pooling_strategy', args.pooling_strategy,
        '--batch_size', str(args.batch_size),
        '--epochs', str(args.epochs),
        '--lr', str(args.lr),
        '--patience', str(args.patience),
        '--train_model', args.train_model,
        '--model_selection_metric', args.model_selection_metric,
        '--operating_mode', 'threshold',
        '--threshold_metric', args.threshold_metric,
        '--fixed_threshold', f'{final_threshold:.8f}',
        '--threshold_steps', str(args.threshold_steps),
        '--min_pred_pos', str(args.min_pred_pos),
        '--min_pred_pos_rate', str(args.min_pred_pos_rate),
        '--seed', str(args.seed),
    ]
    if args.save_feature_cache:
        final_cmd.append('--save_feature_cache')
    if args.use_md_prior:
        final_cmd.extend([
            '--use_md_prior',
            '--md_prior_dir', args.md_prior_dir,
            '--md_batch_size', str(args.md_batch_size),
            '--md_alpha', str(args.md_alpha),
        ])
    final_cmd.extend(unknown_args)

    print("\n=== Final fit on 200 trainval sequences ===")
    _run_command(final_cmd, cwd=project_dir)

    if args.candidate_input_path:
        predict_cmd = [
            sys.executable,
            'run_predict.py',
            '--out_dir', final_root,
            '--input_path', args.candidate_input_path,
            '--seq_col', args.candidate_seq_col,
            '--sheet_name', str(args.candidate_sheet_name),
            '--input_header_row', str(args.candidate_input_header_row),
            '--limit', str(args.candidate_limit),
            '--output_format', args.candidate_output_format,
            '--inference_csv', args.candidate_inference_csv,
            '--device', str(args.device),
        ]
        _run_command(predict_cmd, cwd=project_dir)

    print("\nSaved threshold CV summary to", os.path.join(args.out_dir, 'threshold_cv_summary.json'))
    print("Saved threshold CV rows to", csv_path)
    print("Final model dir:", final_root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='Summary_Seq_250+1000_all-metrics_20260319.xlsx')
    parser.add_argument('--split_plan_path', default=os.path.join('output', 'wet250_splits', 'split_plan.json'))
    parser.add_argument('--out_dir', default=os.path.join('output', 'wet250_two_stage'))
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
    parser.add_argument('--threshold_metric', type=str, default='precision',
                        choices=['mcc', 'f1', 'precision', 'recall'])
    parser.add_argument('--threshold_steps', type=int, default=200)
    parser.add_argument('--min_pred_pos', type=int, default=8)
    parser.add_argument('--min_pred_pos_rate', type=float, default=0.08)
    parser.add_argument('--candidate_input_path', default='')
    parser.add_argument('--candidate_seq_col', default='Sequence')
    parser.add_argument('--candidate_sheet_name', default=0)
    parser.add_argument('--candidate_input_header_row', type=int, default=0)
    parser.add_argument('--candidate_limit', type=int, default=0)
    parser.add_argument('--candidate_output_format', default='wide', choices=['wide', 'long'])
    parser.add_argument('--candidate_inference_csv', default='conditional_predictions.csv')
    args, unknown_args = parser.parse_known_args()
    args.device = resolve_torch_device(args.device)
    main(args, unknown_args)
