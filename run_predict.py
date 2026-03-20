import argparse
import json
import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import ConditionalGelDataset
from features import build_ph_feature_matrix
from md_pretrain import build_md_prior_from_groups, load_md_prior_bundle
from models import ConditionalPeptideGelModel
from sequence_features import get_sequence_features
from utils import load_pickle, resolve_torch_device


def normalize_ph_values(ph_values, meta):
    norm = meta.get('ph_normalization', {'center': 7.0, 'scale': 2.0})
    center = float(norm.get('center', 7.0))
    scale = float(norm.get('scale', 2.0))
    ph_values = np.asarray(ph_values, dtype=np.float32)
    return ((ph_values - center) / scale).astype(np.float32)


def build_prediction_dataset(sequences, ph_values, scaler, meta, batch_size, device):
    pooling_strategy = meta.get('args', {}).get('pooling_strategy', 'mean')
    base_features = get_sequence_features(
        sequences,
        pooling_strategy=pooling_strategy,
        batch_size=batch_size,
        device=device,
    )
    md_bundle = None
    if meta.get('uses_md_prior'):
        md_bundle = load_md_prior_bundle(meta.get('md_prior_dir', ''), device=device)
        base_features['md_prior'] = build_md_prior_from_groups(
            {'esm': base_features['esm'], 'manual': base_features['manual']},
            bundle=md_bundle,
            batch_size=batch_size,
            device=device,
        )

    num_sequences = len(sequences)
    num_ph = len(ph_values)
    seq_indices = np.repeat(np.arange(num_sequences), num_ph)
    sample_sequences = [sequences[idx] for idx in seq_indices]
    sample_ph = np.tile(np.asarray(ph_values, dtype=np.float32), num_sequences)

    groups_raw = {
        'esm': base_features['esm'][seq_indices],
        'manual': base_features['manual'][seq_indices],
        'ph': build_ph_feature_matrix(sample_sequences, sample_ph),
    }
    if 'md_prior' in base_features:
        groups_raw['md'] = base_features['md_prior'][seq_indices]
    groups = scaler.transform_groups(groups_raw)

    return ConditionalGelDataset(
        esm_features=groups['esm'],
        manual_features=groups['manual'],
        ph_features=groups['ph'],
        ph_values=normalize_ph_values(sample_ph, meta),
        labels=np.zeros((len(sample_ph), 1), dtype=np.float32),
        md_features=groups.get('md'),
    )


def main(args):
    print("Using device:", args.device)
    with open(os.path.join(args.out_dir, 'meta.json'), 'r', encoding='utf-8') as f:
        meta = json.load(f)

    if meta.get('task') != 'conditional_binary':
        raise ValueError("当前 run_predict.py 仅支持新的 conditional_binary 训练产物。")

    scaler = load_pickle(os.path.join(args.out_dir, 'scaler.pkl'))
    thresholds = np.load(os.path.join(args.out_dir, 'thresholds.npy'))
    threshold = float(thresholds.reshape(-1)[0]) if thresholds.size else float(meta.get('threshold', 0.5))

    amino_acids = "ACDEFGHIKLMNPQRSTVWY"
    seq_length = args.seq_length
    sequences = [''.join(random.choice(amino_acids) for _ in range(seq_length)) for _ in range(args.num_sequences)]
    ph_values = meta.get('ph_values', [5, 6, 7, 8, 9])

    ds = build_prediction_dataset(sequences, ph_values, scaler, meta, batch_size=args.batch_size, device=args.device)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    if meta.get('model_type', 'deep') == 'deep':
        state = torch.load(os.path.join(args.out_dir, 'model.pt'), map_location=args.device)
        dims = meta['dims']
        model = ConditionalPeptideGelModel(
            d_esm=dims['esm'],
            d_manual=dims['manual'],
            d_ph=dims['ph'],
            d_md=dims.get('md', 0),
        ).to(args.device)
        model.load_state_dict(state)
        model.eval()

        rows = []
        with torch.no_grad():
            for batch_x, _ in loader:
                for key in batch_x:
                    batch_x[key] = batch_x[key].to(args.device)
                logits = model(
                    batch_x['esm'],
                    batch_x['manual'],
                    batch_x['ph_feats'],
                    batch_x['ph_value'],
                    batch_x.get('md'),
                )
                rows.append(torch.sigmoid(logits).cpu().numpy())
        probs = np.vstack(rows).reshape(len(sequences), len(ph_values))
    else:
        model = load_pickle(os.path.join(args.out_dir, 'model.pkl'))
        X = np.hstack([
            ds.esm_features.numpy(),
            ds.manual_features.numpy(),
            ds.ph_features.numpy(),
            ds.md_features.numpy() if ds.md_features is not None else np.zeros((len(ds), 0), dtype=np.float32),
        ])
        probs = model.predict_proba(X)[:, 1].reshape(len(sequences), len(ph_values))

    preds = (probs >= threshold).astype(int)

    rows = []
    for i, seq in enumerate(sequences):
        row = {'序列': seq}
        keep = False
        for j, ph in enumerate(ph_values):
            suffix = str(int(ph)) if float(ph).is_integer() else str(ph)
            row[f'pH={suffix}_prob'] = float(probs[i, j])
            row[f'pH={suffix}_pred'] = int(preds[i, j])
            if probs[i, j] >= args.prob_threshold:
                keep = True
        if keep:
            rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.out_dir, args.inference_csv)
    df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print("Saved predictions to", out_csv)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', default='output')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_sequences', type=int, default=40000)
    parser.add_argument('--seq_length', type=int, default=6)
    parser.add_argument('--prob_threshold', type=float, default=0.8)
    parser.add_argument('--inference_csv', default='conditional_predictions.csv')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    args.device = resolve_torch_device(args.device)
    main(args)
