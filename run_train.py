import argparse
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader

from data import PH_COLUMNS, PH_VALUES, build_conditional_samples, load_data, multilabel_split
from dataset import ConditionalGelDataset
from esm_embed import get_esm_embeddings
from features import build_ph_feature_matrix, compute_manual_features
from models import ConditionalPeptideGelModel
from scaler import GroupScaler
from train import compute_binary_metrics, eval_logits, find_best_thresholds, train_model
from utils import save_json, save_pickle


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


def _assemble_groups(sequences, base_features, samples):
    seq_indices = samples['sequence_indices']
    sample_sequences = [sequences[idx] for idx in seq_indices]
    return {
        'esm': base_features['esm'][seq_indices],
        'manual': base_features['manual'][seq_indices],
        'ph': build_ph_feature_matrix(sample_sequences, samples['ph_values']),
    }


def _build_dataset_from_scaled_groups(groups, samples):
    return ConditionalGelDataset(
        esm_features=groups['esm'],
        manual_features=groups['manual'],
        ph_features=groups['ph'],
        ph_values=normalize_ph_values(samples['ph_values']),
        labels=samples['labels'],
    )


def main(args):
    sequences, wide_labels = load_data(args.data_path)
    wide_labels = wide_labels.astype(np.float32)

    train_idx, val_idx, test_idx = multilabel_split(
        wide_labels,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.seed,
    )

    base_features = {
        'manual': compute_manual_features(sequences),
        'esm': get_esm_embeddings(
            sequences,
            pooling_strategy=args.pooling_strategy,
            batch_size=args.batch_size,
        ),
    }

    train_samples = build_conditional_samples(wide_labels, base_indices=train_idx, ph_values=PH_VALUES)
    val_samples = build_conditional_samples(wide_labels, base_indices=val_idx, ph_values=PH_VALUES)
    test_samples = build_conditional_samples(wide_labels, base_indices=test_idx, ph_values=PH_VALUES)

    groups_train_raw = _assemble_groups(sequences, base_features, train_samples)
    groups_val_raw = _assemble_groups(sequences, base_features, val_samples)
    groups_test_raw = _assemble_groups(sequences, base_features, test_samples)

    scaler = GroupScaler(alphas={'esm': 0.4, 'manual': 0.3, 'ph': 0.3})
    scaler.fit(groups_train_raw)
    groups_train = scaler.transform_groups(groups_train_raw)
    groups_val = scaler.transform_groups(groups_val_raw)
    groups_test = scaler.transform_groups(groups_test_raw)

    os.makedirs(args.out_dir, exist_ok=True)

    if args.train_model == "deep":
        train_ds = _build_dataset_from_scaled_groups(groups_train, train_samples)
        val_ds = _build_dataset_from_scaled_groups(groups_val, val_samples)
        test_ds = _build_dataset_from_scaled_groups(groups_test, test_samples)

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

        model = ConditionalPeptideGelModel(
            d_esm=groups_train['esm'].shape[1],
            d_manual=groups_train['manual'].shape[1],
            d_ph=groups_train['ph'].shape[1],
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
        )

        val_probs, val_true = eval_logits(model, val_loader)
        best_ts = find_best_thresholds(val_probs, val_true)
        threshold = float(best_ts[0])

        test_probs, test_true = eval_logits(model, test_loader)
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
        threshold = float(find_best_thresholds(val_probs, y_val.reshape(-1, 1))[0])

        test_probs = model.predict_proba(X_te)[:, 1:2]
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
        'dims': {
            'esm': int(groups_train['esm'].shape[1]),
            'manual': int(groups_train['manual'].shape[1]),
            'ph': int(groups_train['ph'].shape[1]),
        },
        'ph_cols': list(PH_COLUMNS),
        'ph_values': [float(v) for v in PH_VALUES.tolist()],
        'ph_normalization': {'center': 7.0, 'scale': 2.0},
        'threshold': float(threshold),
        'split_sizes': {
            'train_sequences': int(len(train_idx)),
            'val_sequences': int(len(val_idx)),
            'test_sequences': int(len(test_idx)),
            'train_samples': int(train_samples['labels'].shape[0]),
            'val_samples': int(val_samples['labels'].shape[0]),
            'test_samples': int(test_samples['labels'].shape[0]),
        },
        'args': args_dict,
    }
    save_json(meta, os.path.join(args.out_dir, 'meta.json'))

    print("Saved artifacts to", args.out_dir)
    print("Test metrics:")
    print_binary_metrics(test_metrics, PH_VALUES)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="AI训练-多肽序列.xlsx")
    parser.add_argument("--pooling_strategy", default="mean", choices=["mean", "cls"])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--out_dir", default="output")
    parser.add_argument("--test_size", type=float, default=0.1)
    parser.add_argument("--val_size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_model", type=str, default="deep", choices=["deep", "logistic"])
    args = parser.parse_args()
    args.device = "cpu"
    main(args)
