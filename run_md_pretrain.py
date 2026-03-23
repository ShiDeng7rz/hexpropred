import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from md_data import (
    DEFAULT_MD_TARGET_SET,
    get_md_target_weights,
    load_md_pretrain_frame,
    resolve_md_target_spec,
    split_md_pretrain_indices,
)
from md_models import MDPretrainModel
from md_pretrain import (
    MDPretrainDataset,
    build_md_input_matrices,
    prepare_md_targets,
    save_md_prior_bundle,
    train_md_pretrain_model,
)
from sequence_features import get_sequence_features
from utils import make_torch_generator, resolve_torch_device, set_global_seed


def resolve_target_scaling(target_set, scaling):
    if scaling != 'auto':
        return str(scaling)
    return 'robust' if str(target_set).strip().lower() == 'focused_v2' else 'zscore'


def main(args):
    print("Using device:", args.device)
    set_global_seed(args.seed, deterministic=True)
    print("Using seed:", args.seed)
    target_spec = resolve_md_target_spec(args.target_set)
    target_scaling = resolve_target_scaling(target_spec['name'], args.target_scaling)
    print("Using MD target set:", target_spec['name'])
    print("Target columns:", ', '.join(target_spec['columns']))
    print("Target scaling:", target_scaling)

    frame = load_md_pretrain_frame(
        args.data_path,
        use_seq200=args.use_seq200,
        target_columns=target_spec['columns'],
    )
    sequences = frame['Sequence'].astype(str).str.strip().tolist()
    targets = frame[target_spec['columns']].to_numpy(dtype=np.float32)

    raw_groups = get_sequence_features(
        sequences,
        pooling_strategy=args.pooling_strategy,
        batch_size=args.batch_size,
        device=args.device,
        feature_cache_path=args.feature_cache,
        save_if_missing=args.save_feature_cache,
    )

    train_idx, val_idx = split_md_pretrain_indices(
        n_samples=len(sequences),
        val_size=args.val_size,
        random_state=args.seed,
    )

    input_scaler, X_train, X_val = build_md_input_matrices(
        raw_groups=raw_groups,
        train_idx=train_idx,
        val_idx=val_idx,
        alphas={'esm': args.esm_alpha, 'manual': args.manual_alpha},
    )
    target_scaler, y_train, y_val, mask_train, mask_val = prepare_md_targets(
        targets,
        train_idx,
        val_idx,
        scaling_method=target_scaling,
    )

    train_ds = MDPretrainDataset(X_train, y_train, mask_train)
    val_ds = MDPretrainDataset(X_val, y_val, mask_val)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.train_batch_size,
        shuffle=True,
        drop_last=False,
        generator=make_torch_generator(args.seed),
    )
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False)

    model = MDPretrainModel(
        input_dim=X_train.shape[1],
        target_dim=y_train.shape[1],
        encoder_hidden=args.encoder_hidden,
        latent_dim=args.latent_dim,
        head_hidden=args.head_hidden,
        dropout=args.dropout,
    ).to(args.device)

    target_weights = get_md_target_weights(target_spec['columns'], target_set=target_spec['name'])
    model, best_metrics = train_md_pretrain_model(
        model,
        train_loader,
        val_loader,
        target_scaler=target_scaler,
        target_weights=target_weights,
        target_columns=target_spec['columns'],
        num_epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        device=args.device,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    meta = {
        'task': 'md_prior_pretrain',
        'data_path': os.path.abspath(args.data_path),
        'use_seq200': bool(args.use_seq200),
        'num_sequences': int(len(sequences)),
        'train_size': int(len(train_idx)),
        'val_size': int(len(val_idx)),
        'target_set': target_spec['name'],
        'target_description': target_spec['description'],
        'target_scaling': target_scaling,
        'input_groups': ['esm', 'manual'],
        'input_dim': int(X_train.shape[1]),
        'target_dim': int(y_train.shape[1]),
        'target_columns': list(target_spec['columns']),
        'target_weights': {col: float(w) for col, w in zip(target_spec['columns'], target_weights.tolist())},
        'encoder_hidden': int(args.encoder_hidden),
        'latent_dim': int(args.latent_dim),
        'head_hidden': int(args.head_hidden),
        'dropout': float(args.dropout),
        'pooling_strategy': args.pooling_strategy,
        'best_val_metrics': best_metrics,
        'args': {
            'epochs': int(args.epochs),
            'lr': float(args.lr),
            'patience': int(args.patience),
            'seed': int(args.seed),
            'train_batch_size': int(args.train_batch_size),
            'eval_batch_size': int(args.eval_batch_size),
            'esm_alpha': float(args.esm_alpha),
            'manual_alpha': float(args.manual_alpha),
            'target_set': target_spec['name'],
            'target_scaling': target_scaling,
        },
    }
    save_md_prior_bundle(
        out_dir=args.out_dir,
        model=model,
        input_scaler=input_scaler,
        target_scaler=target_scaler,
        meta=meta,
    )

    print("Saved MD prior bundle to", args.out_dir)
    print(
        "Best validation metrics:",
        f"val_loss={best_metrics.get('val_loss', float('nan')):.4f}",
        f"mean_corr={best_metrics.get('mean_corr', float('nan')):.4f}",
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='Summary_Seq_250+1000_all-metrics_20260319.xlsx')
    parser.add_argument('--out_dir', default=os.path.join('output', 'md_prior_v2'))
    parser.add_argument('--device', default='auto')
    parser.add_argument('--feature_cache', default='')
    parser.add_argument('--save_feature_cache', action='store_true')
    parser.add_argument('--use_seq200', action='store_true')
    parser.add_argument('--target_set', default=DEFAULT_MD_TARGET_SET, choices=['all_v1', 'focused_v2'])
    parser.add_argument('--target_scaling', default='auto', choices=['auto', 'zscore', 'robust'])
    parser.add_argument('--pooling_strategy', default='mean', choices=['mean', 'cls'])
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--train_batch_size', type=int, default=64)
    parser.add_argument('--eval_batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--val_size', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--encoder_hidden', type=int, default=128)
    parser.add_argument('--latent_dim', type=int, default=32)
    parser.add_argument('--head_hidden', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--esm_alpha', type=float, default=0.7)
    parser.add_argument('--manual_alpha', type=float, default=0.3)
    args = parser.parse_args()
    args.device = resolve_torch_device(args.device)
    main(args)
