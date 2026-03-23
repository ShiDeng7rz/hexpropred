import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

MD_TARGET_COLUMNS_ALL_V1 = [
    'AF3_Score',
    'RMSD_mean',
    'RMSD_std',
    'RMSD_drf',
    'RMSF_median',
    'RMSF_std',
    'Rg_mean',
    'Rg_std',
    'HB_mean',
    'HB_std',
    'HB_drf',
    'SASA_mean',
    'SASA_std',
    'SASA_min',
    'Tm_HB(K)',
    'Tm_HB_std(K)',
    'Tm_SASA(K)',
    'Tm_SASA_std(K)',
    'Tm_Rg(K)',
    'Tm_Rg_std(K)',
]

MD_TARGET_COLUMNS_FOCUSED_V2 = [
    'SASA_std',
    'Rg_std',
    'RMSF_median',
    'RMSF_std',
    'Tm_SASA(K)',
    'Tm_SASA_std(K)',
]

MD_TARGET_WEIGHTS_ALL_V1 = {
    'AF3_Score': 0.25,
    'RMSD_mean': 0.4,
    'RMSD_std': 0.6,
    'RMSD_drf': 0.4,
    'RMSF_median': 1.2,
    'RMSF_std': 1.0,
    'Rg_mean': 0.5,
    'Rg_std': 1.2,
    'HB_mean': 0.8,
    'HB_std': 0.5,
    'HB_drf': 0.4,
    'SASA_mean': 0.9,
    'SASA_std': 1.4,
    'SASA_min': 0.8,
    'Tm_HB(K)': 0.6,
    'Tm_HB_std(K)': 0.35,
    'Tm_SASA(K)': 1.2,
    'Tm_SASA_std(K)': 1.1,
    'Tm_Rg(K)': 0.7,
    'Tm_Rg_std(K)': 0.35,
}

MD_TARGET_WEIGHTS_FOCUSED_V2 = {
    'SASA_std': 1.5,
    'Rg_std': 1.3,
    'RMSF_median': 1.3,
    'RMSF_std': 1.1,
    'Tm_SASA(K)': 1.0,
    'Tm_SASA_std(K)': 0.9,
}

MD_TARGET_SET_CONFIGS = {
    'all_v1': {
        'columns': MD_TARGET_COLUMNS_ALL_V1,
        'weights': MD_TARGET_WEIGHTS_ALL_V1,
        'description': 'All MD targets used in the original A1 pretraining setup.',
    },
    'focused_v2': {
        'columns': MD_TARGET_COLUMNS_FOCUSED_V2,
        'weights': MD_TARGET_WEIGHTS_FOCUSED_V2,
        'description': 'Focused dynamic/thermal stability targets for MD prior V2.',
    },
}

DEFAULT_MD_TARGET_SET = 'focused_v2'
MD_TARGET_COLUMNS = MD_TARGET_COLUMNS_ALL_V1


def _normalize_columns(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def resolve_md_target_spec(target_set=DEFAULT_MD_TARGET_SET):
    key = str(target_set).strip().lower()
    if key not in MD_TARGET_SET_CONFIGS:
        available = ', '.join(sorted(MD_TARGET_SET_CONFIGS.keys()))
        raise ValueError(f"Unsupported target_set={target_set}. Available: {available}")
    config = MD_TARGET_SET_CONFIGS[key]
    return {
        'name': key,
        'columns': list(config['columns']),
        'weights': {col: float(config['weights'].get(col, 1.0)) for col in config['columns']},
        'description': str(config.get('description', '')),
    }


def load_md_sheet(data_path, sheet_name):
    df = pd.read_excel(data_path, sheet_name=sheet_name, header=1)
    df = _normalize_columns(df)

    required = ['Sequence'] + MD_TARGET_COLUMNS_ALL_V1
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{sheet_name} 缺少必要列: {missing}")

    out = df[required].copy()
    out['Sequence'] = out['Sequence'].astype(str).str.strip()
    out = out[out['Sequence'].ne('')].copy()
    out = out.drop_duplicates(subset=['Sequence'], keep='first').reset_index(drop=True)
    for col in MD_TARGET_COLUMNS_ALL_V1:
        out[col] = pd.to_numeric(out[col], errors='coerce')
    return out


def load_md_pretrain_frame(data_path, use_seq200=False, target_columns=None):
    frames = [load_md_sheet(data_path, 'Seq-1000')]
    if use_seq200:
        frames.append(load_md_sheet(data_path, 'Seq-200'))
    frame = pd.concat(frames, axis=0, ignore_index=True)
    frame = frame.drop_duplicates(subset=['Sequence'], keep='first').reset_index(drop=True)

    if target_columns is None:
        target_columns = MD_TARGET_COLUMNS_ALL_V1
    keep = ['Sequence'] + list(target_columns)
    return frame[keep].copy()


def get_md_target_weights(columns=None, target_set=None):
    if target_set is not None:
        spec = resolve_md_target_spec(target_set)
        columns = spec['columns'] if columns is None else columns
        weights = spec['weights']
    else:
        columns = MD_TARGET_COLUMNS_ALL_V1 if columns is None else columns
        weights = MD_TARGET_WEIGHTS_ALL_V1
    return np.asarray([float(weights.get(col, 1.0)) for col in columns], dtype=np.float32)


def split_md_pretrain_indices(n_samples, val_size=0.1, random_state=42):
    all_idx = np.arange(int(n_samples), dtype=np.int64)
    train_idx, val_idx = train_test_split(all_idx, test_size=val_size, random_state=random_state, shuffle=True)
    return np.asarray(train_idx, dtype=np.int64), np.asarray(val_idx, dtype=np.int64)
