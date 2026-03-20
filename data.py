import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, StratifiedShuffleSplit

try:
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
except ImportError:
    MultilabelStratifiedShuffleSplit = None
    MultilabelStratifiedKFold = None

PH_COLUMNS = ['pH=5', 'pH=6', 'pH=7', 'pH=8', 'pH=9']
PH_VALUES = np.array([5, 6, 7, 8, 9], dtype=np.float32)


def _normalize_experiment_columns(df):
    df = df.copy()
    rename_map = {}
    if 'Sequence' in df.columns and '序列' not in df.columns:
        rename_map['Sequence'] = '序列'
    for raw, canon in zip(['pH5', 'pH6', 'pH7', 'pH8', 'pH9'], PH_COLUMNS):
        if raw in df.columns and canon not in df.columns:
            rename_map[raw] = canon
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def _read_experiment_frame(data_path, seq_col='序列'):
    xf = pd.ExcelFile(data_path)
    if 'Seq-250' in xf.sheet_names:
        df = pd.read_excel(data_path, sheet_name='Seq-250', header=1)
    else:
        df0 = pd.read_excel(data_path, header=1)
        df1 = df0.iloc[:, :7]
        df2 = df0.iloc[:, 9:16]
        df2.columns = df2.columns.str.replace(r'\.\d+$', '', regex=True)
        df = pd.concat([df1, df2], axis=0, ignore_index=True)

    df = _normalize_experiment_columns(df)

    for c in PH_COLUMNS:
        if c not in df.columns:
            raise ValueError(f"Excel 中未找到列: {c}")
    if seq_col not in df.columns:
        raise ValueError(f"Excel 中未找到序列列: {seq_col}")
    return df


def load_data(data_path, seq_col='序列'):
    df = _read_experiment_frame(data_path, seq_col=seq_col)

    sequences = []
    ph_matrix = []
    for _, row in df.iterrows():
        raw = row.get(seq_col)
        if pd.isna(raw):
            continue
        seq = str(raw).strip()
        sequences.append(seq)

        vals = []
        for c in PH_COLUMNS:
            v = row.get(c)
            if pd.isna(v):
                vals.append(0)
            else:
                try:
                    vals.append(int(v))
                except Exception:
                    vals.append(int(float(v)))
        ph_matrix.append(vals)

    if len(sequences) == 0:
        raise ValueError("未解析到任何序列。")
    labels = np.array(ph_matrix, dtype=np.float32)
    return sequences, labels


def load_conditional_data(data_path, seq_col='序列'):
    sequences, labels = load_data(data_path, seq_col=seq_col)
    records = []
    for seq_idx, (seq, row) in enumerate(zip(sequences, labels)):
        for ph_col, ph_value, y in zip(PH_COLUMNS, PH_VALUES, row):
            records.append({
                'sequence_index': seq_idx,
                'sequence': seq,
                'ph_col': ph_col,
                'ph': float(ph_value),
                'label': float(y),
            })
    return sequences, labels, records, list(PH_COLUMNS), PH_VALUES.copy()


def build_conditional_samples(labels, base_indices=None, ph_values=None):
    labels = np.asarray(labels, dtype=np.float32)
    if labels.ndim != 2:
        raise ValueError(f"labels must have shape [N, num_ph], but got {labels.shape}")

    if ph_values is None:
        ph_values = PH_VALUES
    ph_values = np.asarray(ph_values, dtype=np.float32)
    if labels.shape[1] != len(ph_values):
        raise ValueError("labels 的列数与 ph_values 长度不一致。")

    if base_indices is None:
        base_indices = np.arange(labels.shape[0], dtype=np.int64)
    else:
        base_indices = np.asarray(base_indices, dtype=np.int64)

    seq_indices = []
    sample_ph = []
    sample_labels = []
    for seq_idx in base_indices:
        for ph_idx, ph_value in enumerate(ph_values):
            seq_indices.append(int(seq_idx))
            sample_ph.append(float(ph_value))
            sample_labels.append(float(labels[seq_idx, ph_idx]))

    return {
        'sequence_indices': np.asarray(seq_indices, dtype=np.int64),
        'ph_values': np.asarray(sample_ph, dtype=np.float32),
        'labels': np.asarray(sample_labels, dtype=np.float32).reshape(-1, 1),
    }


def multilabel_split(y, test_size=0.1, val_size=0.1, random_state=42):
    y_np = np.asarray(y, dtype=np.int32)
    idx = np.arange(len(y_np))
    val_ratio_in_trainval = val_size / (1 - test_size)

    if MultilabelStratifiedShuffleSplit is not None:
        mss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_val_idx, test_idx = next(mss.split(idx, y_np))
        mss2 = MultilabelStratifiedShuffleSplit(
            n_splits=1,
            test_size=val_ratio_in_trainval,
            random_state=random_state,
        )
        train_idx, val_idx = next(mss2.split(train_val_idx, y_np[train_val_idx]))
        train_idx = train_val_idx[train_idx]
        val_idx = train_val_idx[val_idx]
        return train_idx, val_idx, test_idx

    stratify_target = y_np.sum(axis=1)
    unique, counts = np.unique(stratify_target, return_counts=True)
    if len(unique) < 2 or counts.min() < 2:
        rng = np.random.default_rng(random_state)
        shuffled = rng.permutation(idx)
        n_test = max(1, int(round(len(shuffled) * test_size)))
        n_val = max(1, int(round(len(shuffled) * val_size)))
        test_idx = shuffled[:n_test]
        val_idx = shuffled[n_test:n_test + n_val]
        train_idx = shuffled[n_test + n_val:]
        return train_idx, val_idx, test_idx

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_rel, test_rel = next(sss1.split(idx, stratify_target))
    train_val_idx = idx[train_val_rel]
    test_idx = idx[test_rel]

    stratify_train_val = stratify_target[train_val_idx]
    unique_tv, counts_tv = np.unique(stratify_train_val, return_counts=True)
    if len(unique_tv) < 2 or counts_tv.min() < 2:
        rng = np.random.default_rng(random_state)
        shuffled = rng.permutation(train_val_idx)
        n_val = max(1, int(round(len(train_val_idx) * val_ratio_in_trainval)))
        val_idx = shuffled[:n_val]
        train_idx = shuffled[n_val:]
        return train_idx, val_idx, test_idx

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio_in_trainval, random_state=random_state)
    train_rel, val_rel = next(sss2.split(train_val_idx, stratify_train_val))
    train_idx = train_val_idx[train_rel]
    val_idx = train_val_idx[val_rel]
    return train_idx, val_idx, test_idx


def label_split(y, test_size=0.1, val_size=0.1, random_state=42):
    y_np = np.asarray(y, dtype=np.int32)
    n = len(y_np)

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    all_idx = np.arange(n)
    trainval_idx, test_idx = next(sss1.split(all_idx, y_np))

    # ② 划分 val（注意 val_size 是相对于总样本，需要换算）
    rel_val_size = val_size / (1 - test_size)

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_val_size, random_state=random_state)
    train_rel, val_rel = next(sss2.split(trainval_idx, y_np[trainval_idx]))

    train_idx = trainval_idx[train_rel]
    val_idx = trainval_idx[val_rel]

    return train_idx, val_idx, test_idx


def _fallback_stratify_target(y_np):
    y_np = np.asarray(y_np, dtype=np.int32)
    if y_np.ndim == 1:
        return y_np
    return y_np.sum(axis=1).astype(np.int32)


def split_multilabel_holdout(y, test_size=0.2, random_state=42):
    y_np = np.asarray(y, dtype=np.int32)
    idx = np.arange(len(y_np))

    if MultilabelStratifiedShuffleSplit is not None:
        splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(idx, y_np))
        return np.asarray(train_idx, dtype=np.int64), np.asarray(test_idx, dtype=np.int64)

    stratify_target = _fallback_stratify_target(y_np)
    unique, counts = np.unique(stratify_target, return_counts=True)
    if len(unique) < 2 or counts.min() < 2:
        rng = np.random.default_rng(random_state)
        shuffled = rng.permutation(idx)
        n_test = max(1, int(round(len(shuffled) * test_size)))
        test_idx = shuffled[:n_test]
        train_idx = shuffled[n_test:]
        return train_idx, test_idx

    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_rel, test_rel = next(sss.split(idx, stratify_target))
    return idx[train_rel], idx[test_rel]


def split_multilabel_train_val(y, val_size=0.2, random_state=42):
    y_np = np.asarray(y, dtype=np.int32)
    idx = np.arange(len(y_np))

    if MultilabelStratifiedShuffleSplit is not None:
        splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
        train_idx, val_idx = next(splitter.split(idx, y_np))
        return np.asarray(train_idx, dtype=np.int64), np.asarray(val_idx, dtype=np.int64)

    stratify_target = _fallback_stratify_target(y_np)
    unique, counts = np.unique(stratify_target, return_counts=True)
    if len(unique) < 2 or counts.min() < 2:
        rng = np.random.default_rng(random_state)
        shuffled = rng.permutation(idx)
        n_val = max(1, int(round(len(shuffled) * val_size)))
        val_idx = shuffled[:n_val]
        train_idx = shuffled[n_val:]
        return train_idx, val_idx

    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    train_rel, val_rel = next(sss.split(idx, stratify_target))
    return idx[train_rel], idx[val_rel]


def make_holdout_cv_splits(y, holdout_size=0.2, n_splits=5, random_state=42):
    y_np = np.asarray(y, dtype=np.int32)
    trainval_idx, test_idx = split_multilabel_holdout(y_np, test_size=holdout_size, random_state=random_state)
    trainval_idx = np.asarray(trainval_idx, dtype=np.int64)
    test_idx = np.asarray(test_idx, dtype=np.int64)

    y_trainval = y_np[trainval_idx]
    folds = []
    if MultilabelStratifiedKFold is not None:
        splitter = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        for train_rel, val_rel in splitter.split(trainval_idx, y_trainval):
            folds.append({
                'train_idx': trainval_idx[train_rel].astype(np.int64).tolist(),
                'val_idx': trainval_idx[val_rel].astype(np.int64).tolist(),
            })
    else:
        stratify_target = _fallback_stratify_target(y_trainval)
        unique, counts = np.unique(stratify_target, return_counts=True)
        if len(unique) < n_splits or counts.min() < n_splits:
            splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            split_iter = splitter.split(trainval_idx)
        else:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            split_iter = splitter.split(trainval_idx, stratify_target)
        for train_rel, val_rel in split_iter:
            folds.append({
                'train_idx': trainval_idx[train_rel].astype(np.int64).tolist(),
                'val_idx': trainval_idx[val_rel].astype(np.int64).tolist(),
            })

    return {
        'holdout_size': float(holdout_size),
        'n_splits': int(n_splits),
        'random_state': int(random_state),
        'trainval_idx': trainval_idx.astype(np.int64).tolist(),
        'test_idx': test_idx.astype(np.int64).tolist(),
        'folds': folds,
    }
