import argparse
import json
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader

from data import (
    PH_COLUMNS,
    PH_VALUES,
    build_conditional_samples,
    load_data,
    multilabel_split,
    split_multilabel_train_val,
)
from dataset import ConditionalGelDataset
from features import build_ph_feature_matrix
from md_pretrain import build_md_prior_from_groups, load_md_prior_bundle
from models import ConditionalPeptideGelModel
from scaler import GroupScaler
from sequence_features import get_sequence_features
from train import (
    build_topk_sweep,
    build_threshold_sweep,
    compute_binary_metrics,
    compute_topk_binary_metrics,
    eval_logits,
    select_binary_operating_point,
    select_topk_operating_point,
    train_model,
)
from utils import make_torch_generator, resolve_torch_device, save_json, save_pickle, set_global_seed


def normalize_ph_values(ph_values):
    ph_values = np.asarray(ph_values, dtype=np.float32)
    return ((ph_values - 7.0) / 2.0).astype(np.float32)


def print_binary_metrics(metrics, ph_values):
    print(
        f"precision={metrics.get('precision', float('nan')):.4f}",
        f"recall={metrics.get('recall', float('nan')):.4f}",
        f"f1={metrics.get('f1', float('nan')):.4f}",
        f"mcc={metrics.get('mcc', float('nan')):.4f}",
        f"auroc={metrics.get('auroc', float('nan')):.4f}",
        f"auprc={metrics.get('auprc', float('nan')):.4f}",
        f"pred_pos={metrics.get('positive_count_pred', 0)}",
        f"pred_pos_rate={metrics.get('positive_rate_pred', float('nan')):.4f}",
    )
    for ph in ph_values:
        suffix = str(int(ph)) if float(ph).is_integer() else str(ph)
        support_key = f'pH{suffix}_support'
        if support_key not in metrics:
            continue
        print(
            f"pH={suffix}:",
            f"support={metrics[support_key]}",
            f"prec={metrics.get(f'pH{suffix}_precision', float('nan')):.4f}",
            f"rec={metrics.get(f'pH{suffix}_recall', float('nan')):.4f}",
            f"f1={metrics.get(f'pH{suffix}_f1', float('nan')):.4f}",
            f"mcc={metrics.get(f'pH{suffix}_mcc', float('nan')):.4f}",
            f"auroc={metrics.get(f'pH{suffix}_auroc', float('nan')):.4f}",
            f"auprc={metrics.get(f'pH{suffix}_auprc', float('nan')):.4f}",
        )


def print_threshold_sweep(name, sweep):
    print(name)
    for row in sweep:
        print(
            f"threshold={row['threshold']:.3f}",
            f"prec={row['precision']:.4f}",
            f"rec={row['recall']:.4f}",
            f"f1={row['f1']:.4f}",
            f"mcc={row['mcc']:.4f}",
            f"pred_pos={row['positive_count_pred']}",
            f"pred_pos_rate={row['positive_rate_pred']:.4f}",
        )


def print_topk_sweep(name, sweep):
    print(name)
    for row in sweep:
        print(
            f"topk={row['topk']}",
            f"cutoff={row['score_cutoff']:.4f}",
            f"prec={row['precision']:.4f}",
            f"rec={row['recall']:.4f}",
            f"f1={row['f1']:.4f}",
            f"mcc={row['mcc']:.4f}",
            f"pred_pos={row['positive_count_pred']}",
            f"pred_pos_rate={row['positive_rate_pred']:.4f}",
        )


def _assemble_groups(sequences, base_features, samples):
    seq_indices = samples['sequence_indices']
    sample_sequences = [sequences[idx] for idx in seq_indices]
    groups = {
        'esm': base_features['esm'][seq_indices],
        'manual': base_features['manual'][seq_indices],
        'ph': build_ph_feature_matrix(sample_sequences, samples['ph_values']),
    }
    if 'md_prior' in base_features:
        groups['md'] = base_features['md_prior'][seq_indices]
    return groups


def _build_dataset_from_scaled_groups(groups, samples):
    return ConditionalGelDataset(
        esm_features=groups['esm'],
        manual_features=groups['manual'],
        ph_features=groups['ph'],
        ph_values=normalize_ph_values(samples['ph_values']),
        labels=samples['labels'],
        md_features=groups.get('md'),
    )


def main(args):
    print("Using device:", args.device)
    set_global_seed(args.seed, deterministic=True)
    print("Using seed:", args.seed)
    sequences, wide_labels = load_data(args.data_path)
    wide_labels = wide_labels.astype(np.float32)

    if args.cv_fold is not None and not args.split_plan_path:
        raise ValueError("使用 --cv_fold 时必须同时提供 --split_plan_path。")

    train_idx = val_idx = test_idx = None
    split_plan = None
    if args.split_plan_path:
        with open(args.split_plan_path, 'r', encoding='utf-8') as f:
            split_plan = json.load(f)

        if args.cv_fold is not None:
            folds = split_plan.get('folds', [])
            if args.cv_fold < 0 or args.cv_fold >= len(folds):
                raise ValueError(f"cv_fold={args.cv_fold} 超出范围，fold 数={len(folds)}")
            fold = folds[args.cv_fold]
            train_idx = np.asarray(fold['train_idx'], dtype=np.int64)
            val_idx = np.asarray(fold['val_idx'], dtype=np.int64)
            test_idx = np.asarray(split_plan['test_idx'], dtype=np.int64)
        else:
            trainval_idx = np.asarray(split_plan['trainval_idx'], dtype=np.int64)
            train_rel, val_rel = split_multilabel_train_val(
                wide_labels[trainval_idx],
                val_size=args.val_size,
                random_state=args.seed,
            )
            train_idx = trainval_idx[train_rel]
            val_idx = trainval_idx[val_rel]
            test_idx = np.asarray(split_plan['test_idx'], dtype=np.int64)
    else:
        train_idx, val_idx, test_idx = multilabel_split(
            wide_labels,
            test_size=args.test_size,
            val_size=args.val_size,
            random_state=args.seed,
        )

    base_features = get_sequence_features(
        sequences,
        pooling_strategy=args.pooling_strategy,
        batch_size=args.batch_size,
        device=args.device,
        feature_cache_path=args.feature_cache or None,
        save_if_missing=args.save_feature_cache,
    )
    md_bundle = None
    if args.use_md_prior:
        if not args.md_prior_dir:
            raise ValueError("启用 --use_md_prior 时必须提供 --md_prior_dir。")
        md_bundle = load_md_prior_bundle(args.md_prior_dir, device=args.device)
        base_features['md_prior'] = build_md_prior_from_groups(
            {'esm': base_features['esm'], 'manual': base_features['manual']},
            bundle=md_bundle,
            batch_size=args.md_batch_size,
            device=args.device,
        )

    train_samples = build_conditional_samples(wide_labels, base_indices=train_idx, ph_values=PH_VALUES)
    val_samples = build_conditional_samples(wide_labels, base_indices=val_idx, ph_values=PH_VALUES)
    test_samples = build_conditional_samples(wide_labels, base_indices=test_idx, ph_values=PH_VALUES)

    groups_train_raw = _assemble_groups(sequences, base_features, train_samples)
    groups_val_raw = _assemble_groups(sequences, base_features, val_samples)
    groups_test_raw = _assemble_groups(sequences, base_features, test_samples)

    scaler_alphas = {'esm': 0.4, 'manual': 0.25, 'ph': 0.25}
    if args.use_md_prior:
        scaler_alphas['md'] = args.md_alpha
    else:
        scaler_alphas['manual'] = 0.3
        scaler_alphas['ph'] = 0.3
    scaler = GroupScaler(alphas=scaler_alphas)
    scaler.fit(groups_train_raw)
    groups_train = scaler.transform_groups(groups_train_raw)
    groups_val = scaler.transform_groups(groups_val_raw)
    groups_test = scaler.transform_groups(groups_test_raw)

    os.makedirs(args.out_dir, exist_ok=True)

    if args.train_model == "deep":
        train_ds = _build_dataset_from_scaled_groups(groups_train, train_samples)
        val_ds = _build_dataset_from_scaled_groups(groups_val, val_samples)
        test_ds = _build_dataset_from_scaled_groups(groups_test, test_samples)

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=False,
            generator=make_torch_generator(args.seed),
        )
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

        model = ConditionalPeptideGelModel(
            d_esm=groups_train['esm'].shape[1],
            d_manual=groups_train['manual'].shape[1],
            d_ph=groups_train['ph'].shape[1],
            d_md=groups_train['md'].shape[1] if 'md' in groups_train else 0,
        ).to(args.device)

        model = train_model(
            model,
            train_loader,
            val_loader,
            num_epochs=args.epochs,
            lr=args.lr,
            patience=args.patience,
            labels=train_samples['labels'],
            ph_values=val_samples['ph_values'],
            selection_metric=args.model_selection_metric,
            operating_metric=args.threshold_metric,
            operating_mode=args.operating_mode,
            shortlist_k=args.shortlist_k,
            fixed_threshold=args.fixed_threshold if args.fixed_threshold is not None else None,
            threshold_steps=args.threshold_steps,
            min_pred_pos=args.min_pred_pos,
            min_pred_pos_rate=args.min_pred_pos_rate,
            device=args.device,
        )

        val_probs, val_true = eval_logits(model, val_loader, device=args.device)
        if args.operating_mode == 'topk':
            val_operating_point = select_topk_operating_point(
                val_probs,
                val_true,
                k=args.shortlist_k,
                ph_values=val_samples['ph_values'],
            )
            threshold = float(val_operating_point['score_cutoff'])
        else:
            if args.fixed_threshold is not None:
                threshold = float(args.fixed_threshold)
                val_operating_point = {
                    'threshold': threshold,
                    'metrics': compute_binary_metrics(
                        val_probs,
                        val_true,
                        threshold=threshold,
                        ph_values=val_samples['ph_values'],
                    ),
                }
            else:
                val_operating_point = select_binary_operating_point(
                    val_probs,
                    val_true,
                    metric=args.threshold_metric,
                    num_steps=args.threshold_steps,
                    min_pos=args.min_pred_pos,
                    min_pos_rate=args.min_pred_pos_rate,
                    ph_values=val_samples['ph_values'],
                )
                threshold = float(val_operating_point['threshold'])

        test_probs, test_true = eval_logits(model, test_loader, device=args.device)
        val_sweep_thresholds = sorted({0.3, 0.4, 0.5, 0.6, 0.7, threshold})
        val_sweep = build_threshold_sweep(
            val_probs,
            val_true,
            thresholds=val_sweep_thresholds,
            ph_values=val_samples['ph_values'],
        )
        test_sweep = build_threshold_sweep(
            test_probs,
            test_true,
            thresholds=val_sweep_thresholds,
            ph_values=test_samples['ph_values'],
        )
        report_topk = sorted(set([int(k) for k in args.report_topk] + [int(args.shortlist_k)]))
        val_topk_sweep = build_topk_sweep(
            val_probs,
            val_true,
            ks=report_topk,
            ph_values=val_samples['ph_values'],
        )
        test_topk_sweep = build_topk_sweep(
            test_probs,
            test_true,
            ks=report_topk,
            ph_values=test_samples['ph_values'],
        )
        if args.operating_mode == 'topk':
            test_metrics = compute_topk_binary_metrics(
                test_probs,
                test_true,
                k=args.shortlist_k,
                ph_values=test_samples['ph_values'],
            )
        else:
            test_metrics = compute_binary_metrics(
                test_probs,
                test_true,
                threshold=threshold,
                ph_values=test_samples['ph_values'],
            )

        torch.save(model.state_dict(), os.path.join(args.out_dir, 'model.pt'))
    else:
        X_tr = scaler.transform(groups_train_raw)
        X_val = scaler.transform(groups_val_raw)
        X_te = scaler.transform(groups_test_raw)
        y_tr = train_samples['labels'].reshape(-1)
        y_val = val_samples['labels'].reshape(-1)
        y_te = test_samples['labels'].reshape(-1)

        model = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
        )
        model.fit(X_tr, y_tr)

        val_probs = model.predict_proba(X_val)[:, 1:2]
        if args.operating_mode == 'topk':
            val_operating_point = select_topk_operating_point(
                val_probs,
                y_val.reshape(-1, 1),
                k=args.shortlist_k,
                ph_values=val_samples['ph_values'],
            )
            threshold = float(val_operating_point['score_cutoff'])
        else:
            if args.fixed_threshold is not None:
                threshold = float(args.fixed_threshold)
                val_operating_point = {
                    'threshold': threshold,
                    'metrics': compute_binary_metrics(
                        val_probs,
                        y_val.reshape(-1, 1),
                        threshold=threshold,
                        ph_values=val_samples['ph_values'],
                    ),
                }
            else:
                val_operating_point = select_binary_operating_point(
                    val_probs,
                    y_val.reshape(-1, 1),
                    metric=args.threshold_metric,
                    num_steps=args.threshold_steps,
                    min_pos=args.min_pred_pos,
                    min_pos_rate=args.min_pred_pos_rate,
                    ph_values=val_samples['ph_values'],
                )
                threshold = float(val_operating_point['threshold'])

        test_probs = model.predict_proba(X_te)[:, 1:2]
        val_sweep_thresholds = sorted(set([0.3, 0.4, 0.5, 0.6, 0.7, threshold]))
        val_sweep = build_threshold_sweep(
            val_probs,
            y_val.reshape(-1, 1),
            thresholds=val_sweep_thresholds,
            ph_values=val_samples['ph_values'],
        )
        test_sweep = build_threshold_sweep(
            test_probs,
            y_te.reshape(-1, 1),
            thresholds=val_sweep_thresholds,
            ph_values=test_samples['ph_values'],
        )
        report_topk = sorted(set([int(k) for k in args.report_topk] + [int(args.shortlist_k)]))
        val_topk_sweep = build_topk_sweep(
            val_probs,
            y_val.reshape(-1, 1),
            ks=report_topk,
            ph_values=val_samples['ph_values'],
        )
        test_topk_sweep = build_topk_sweep(
            test_probs,
            y_te.reshape(-1, 1),
            ks=report_topk,
            ph_values=test_samples['ph_values'],
        )
        if args.operating_mode == 'topk':
            test_metrics = compute_topk_binary_metrics(
                test_probs,
                y_te.reshape(-1, 1),
                k=args.shortlist_k,
                ph_values=test_samples['ph_values'],
            )
        else:
            test_metrics = compute_binary_metrics(
                test_probs,
                y_te.reshape(-1, 1),
                threshold=threshold,
                ph_values=test_samples['ph_values'],
            )
        save_pickle(model, os.path.join(args.out_dir, 'model.pkl'))

    save_pickle(scaler, os.path.join(args.out_dir, 'scaler.pkl'))
    np.save(os.path.join(args.out_dir, 'thresholds.npy'), np.asarray([threshold], dtype=np.float32))

    args_dict = vars(args).copy()
    args_dict['device'] = str(args.device)
    meta = {
        'task': 'conditional_binary',
        'model_type': args.train_model,
        'split_plan_path': os.path.abspath(args.split_plan_path) if args.split_plan_path else '',
        'cv_fold': None if args.cv_fold is None else int(args.cv_fold),
        'dims': {
            'esm': int(groups_train['esm'].shape[1]),
            'manual': int(groups_train['manual'].shape[1]),
            'ph': int(groups_train['ph'].shape[1]),
            'md': int(groups_train['md'].shape[1]) if 'md' in groups_train else 0,
        },
        'ph_cols': list(PH_COLUMNS),
        'ph_values': [float(v) for v in PH_VALUES.tolist()],
        'ph_normalization': {'center': 7.0, 'scale': 2.0},
        'threshold': float(threshold),
        'fixed_threshold': None if args.fixed_threshold is None else float(args.fixed_threshold),
        'operating_mode': args.operating_mode,
        'shortlist_k': int(args.shortlist_k),
        'report_topk': [int(k) for k in args.report_topk],
        'uses_md_prior': bool(args.use_md_prior),
        'md_prior_dir': os.path.abspath(args.md_prior_dir) if args.use_md_prior else '',
        'model_selection_metric': args.model_selection_metric,
        'threshold_metric': args.threshold_metric,
        'min_pred_pos': int(args.min_pred_pos),
        'min_pred_pos_rate': float(args.min_pred_pos_rate),
        'split_sizes': {
            'train_sequences': int(len(train_idx)),
            'val_sequences': int(len(val_idx)),
            'test_sequences': int(len(test_idx)),
            'train_samples': int(train_samples['labels'].shape[0]),
            'val_samples': int(val_samples['labels'].shape[0]),
            'test_samples': int(test_samples['labels'].shape[0]),
        },
        'val_threshold_sweep': val_sweep,
        'test_threshold_sweep': test_sweep,
        'val_topk_sweep': val_topk_sweep,
        'test_topk_sweep': test_topk_sweep,
        'args': args_dict,
    }
    save_json(meta, os.path.join(args.out_dir, 'meta.json'))

    print("Saved artifacts to", args.out_dir)
    print(
        f"Selection config: model_selection_metric={args.model_selection_metric} "
        f"threshold_metric={args.threshold_metric} operating_mode={args.operating_mode} "
        f"shortlist_k={args.shortlist_k} min_pred_pos={args.min_pred_pos} "
        f"min_pred_pos_rate={args.min_pred_pos_rate:.3f}"
    )
    if args.operating_mode == 'topk':
        print(f"Selected shortlist size = {args.shortlist_k} (cutoff={threshold:.4f})")
    elif args.fixed_threshold is not None:
        print(f"Using fixed threshold from CV = {threshold:.4f}")
    else:
        print(f"Selected threshold ({args.threshold_metric}) = {threshold:.4f}")
    print(
        "Validation operating point:",
        f"prec={val_operating_point['metrics'].get('precision', float('nan')):.4f}",
        f"rec={val_operating_point['metrics'].get('recall', float('nan')):.4f}",
        f"f1={val_operating_point['metrics'].get('f1', float('nan')):.4f}",
        f"mcc={val_operating_point['metrics'].get('mcc', float('nan')):.4f}",
        f"pred_pos={val_operating_point['metrics'].get('positive_count_pred', 0)}",
    )
    print_threshold_sweep("Validation threshold sweep:", val_sweep)
    print_threshold_sweep("Test threshold sweep:", test_sweep)
    print_topk_sweep("Validation top-k sweep:", val_topk_sweep)
    print_topk_sweep("Test top-k sweep:", test_topk_sweep)
    print("Test metrics:")
    print_binary_metrics(test_metrics, PH_VALUES)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="Summary_Seq_250+1000_all-metrics_20260319.xlsx")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--feature_cache", default="")
    parser.add_argument("--save_feature_cache", action="store_true")
    parser.add_argument("--split_plan_path", default="")
    parser.add_argument("--cv_fold", type=int, default=None)
    parser.add_argument("--pooling_strategy", default="mean", choices=["mean", "cls"])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--use_md_prior", action="store_true")
    parser.add_argument("--md_prior_dir", default="")
    parser.add_argument("--md_batch_size", type=int, default=256)
    parser.add_argument("--md_alpha", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--out_dir", default="output")
    parser.add_argument("--test_size", type=float, default=0.1)
    parser.add_argument("--val_size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_model", type=str, default="deep", choices=["deep", "logistic"])
    parser.add_argument("--model_selection_metric", type=str, default="auprc",
                        choices=["mcc", "f1", "precision", "recall", "auprc", "auroc"])
    parser.add_argument("--operating_mode", type=str, default="topk", choices=["threshold", "topk"])
    parser.add_argument("--threshold_metric", type=str, default="precision",
                        choices=["mcc", "f1", "precision", "recall"])
    parser.add_argument("--fixed_threshold", type=float, default=None)
    parser.add_argument("--shortlist_k", type=int, default=5)
    parser.add_argument("--report_topk", type=int, nargs="*", default=[3, 5, 10])
    parser.add_argument("--threshold_steps", type=int, default=200)
    parser.add_argument("--min_pred_pos", type=int, default=8)
    parser.add_argument("--min_pred_pos_rate", type=float, default=0.08)
    args = parser.parse_args()
    args.device = resolve_torch_device(args.device)
    main(args)
