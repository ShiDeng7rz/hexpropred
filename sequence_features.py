import os

import numpy as np

from esm_embed import get_esm_embeddings
from features import compute_manual_features


def build_sequence_features(sequences, pooling_strategy='mean', batch_size=16, device='cpu'):
    sequences = [str(seq).strip() for seq in sequences]
    return {
        'esm': get_esm_embeddings(
            sequences,
            pooling_strategy=pooling_strategy,
            batch_size=batch_size,
            device=device,
        ),
        'manual': compute_manual_features(sequences),
    }


def save_sequence_feature_cache(cache_path, sequences, groups, meta=None):
    os.makedirs(os.path.dirname(cache_path) or '.', exist_ok=True)
    payload = {
        'sequences': np.asarray([str(seq).strip() for seq in sequences]),
        'esm': np.asarray(groups['esm'], dtype=np.float32),
        'manual': np.asarray(groups['manual'], dtype=np.float32),
    }
    if meta is not None:
        payload['meta'] = np.asarray([meta], dtype=object)
    np.savez_compressed(cache_path, **payload)


def load_sequence_feature_cache(cache_path):
    with np.load(cache_path, allow_pickle=True) as data:
        cache = {
            'sequences': data['sequences'].astype(str).tolist(),
            'esm': np.asarray(data['esm'], dtype=np.float32),
            'manual': np.asarray(data['manual'], dtype=np.float32),
        }
        if 'meta' in data:
            meta_obj = data['meta']
            if len(meta_obj) > 0:
                cache['meta'] = meta_obj[0].item() if hasattr(meta_obj[0], 'item') else meta_obj[0]
    return cache


def lookup_sequence_features(sequences, cache):
    cache_sequences = cache['sequences']
    seq_to_idx = {}
    for idx, seq in enumerate(cache_sequences):
        seq = str(seq).strip()
        if seq not in seq_to_idx:
            seq_to_idx[seq] = idx

    indices = []
    missing = []
    for seq in sequences:
        key = str(seq).strip()
        if key not in seq_to_idx:
            missing.append(key)
        else:
            indices.append(seq_to_idx[key])

    if missing:
        preview = ', '.join(missing[:5])
        raise KeyError(f"Feature cache 缺少 {len(missing)} 条序列，例如: {preview}")

    indices = np.asarray(indices, dtype=np.int64)
    return {
        'esm': np.asarray(cache['esm'][indices], dtype=np.float32),
        'manual': np.asarray(cache['manual'][indices], dtype=np.float32),
    }


def get_missing_sequences(sequences, cache):
    existing = {str(seq).strip() for seq in cache['sequences']}
    missing = []
    seen = set()
    for seq in sequences:
        key = str(seq).strip()
        if key in existing or key in seen:
            continue
        missing.append(key)
        seen.add(key)
    return missing


def merge_sequence_feature_cache(cache, sequences, groups):
    merged_sequences = list(cache['sequences'])
    merged_esm = [np.asarray(row, dtype=np.float32) for row in cache['esm']]
    merged_manual = [np.asarray(row, dtype=np.float32) for row in cache['manual']]

    existing = {str(seq).strip() for seq in merged_sequences}
    for seq, esm_row, manual_row in zip(sequences, groups['esm'], groups['manual']):
        key = str(seq).strip()
        if key in existing:
            continue
        merged_sequences.append(key)
        merged_esm.append(np.asarray(esm_row, dtype=np.float32))
        merged_manual.append(np.asarray(manual_row, dtype=np.float32))
        existing.add(key)

    merged = {
        'sequences': merged_sequences,
        'esm': np.asarray(merged_esm, dtype=np.float32),
        'manual': np.asarray(merged_manual, dtype=np.float32),
    }
    if 'meta' in cache:
        merged['meta'] = cache['meta']
    return merged


def get_sequence_features(
    sequences,
    pooling_strategy='mean',
    batch_size=16,
    device='cpu',
    feature_cache_path=None,
    save_if_missing=False,
):
    if feature_cache_path and os.path.exists(feature_cache_path):
        cache = load_sequence_feature_cache(feature_cache_path)
        try:
            return lookup_sequence_features(sequences, cache)
        except KeyError:
            missing_sequences = get_missing_sequences(sequences, cache)
            if not missing_sequences:
                raise
            groups = build_sequence_features(
                missing_sequences,
                pooling_strategy=pooling_strategy,
                batch_size=batch_size,
                device=device,
            )
            merged_cache = merge_sequence_feature_cache(cache, missing_sequences, groups)
            if save_if_missing:
                save_sequence_feature_cache(
                    feature_cache_path,
                    merged_cache['sequences'],
                    {'esm': merged_cache['esm'], 'manual': merged_cache['manual']},
                    meta=merged_cache.get('meta'),
                )
            return lookup_sequence_features(sequences, merged_cache)

    groups = build_sequence_features(
        sequences,
        pooling_strategy=pooling_strategy,
        batch_size=batch_size,
        device=device,
    )
    if feature_cache_path and save_if_missing:
        save_sequence_feature_cache(
            feature_cache_path,
            sequences,
            groups,
            meta={'pooling_strategy': pooling_strategy, 'batch_size': int(batch_size)},
        )
    return groups
