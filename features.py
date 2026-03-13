import math

import numpy as np

from compute_11_features import (
    AROM_SET,
    HYDRO_SET,
    PKA_ACIDIC,
    PKA_BASIC,
    PKA_CTERM,
    PKA_NTERM,
    aromatic_density,
    avg_hydrophobicity,
    charge_acidic,
    charge_basic,
    clean_seq,
    estimate_pi,
    hp_switch_freq,
    hydro_entropy,
    max_cluster_length,
    net_charge,
    seq_to_hp,
    tpsa_approx,
)

aa_features = {
    'A': [1.80, 0.00, 0, 7.62, 11.50, 0, 6.11, 0.36, 12.28, 89.10, 0, 0, 2.63],
    'R': [-4.50, 12.48, 0, 6.81, 14.28, 1, 10.76, 0.53, 11.49, 174.20, 4, 0, 2.45],
    'N': [-3.50, 0.00, 0, 6.17, 12.82, 1, 5.41, 0.46, 11.00, 132.10, 2, 1, 2.27],
    'D': [-3.50, 3.90, 0, 6.18, 11.68, 1, 2.85, 0.51, 10.97, 133.10, 0, 2, 2.29],
    'C': [2.50, 8.37, 0, 10.93, 13.46, 0, 5.05, 0.35, 14.93, 121.20, 1, 0, 3.36],
    'Q': [-3.50, 0.00, 0, 6.67, 14.45, 1, 5.65, 0.49, 11.28, 146.20, 2, 1, 2.45],
    'E': [-3.50, 4.07, 0, 6.38, 13.57, 1, 3.15, 0.50, 11.19, 147.10, 0, 2, 2.31],
    'G': [-0.40, 0.00, 0, 7.31, 3.40, 0, 6.06, 0.54, 12.01, 75.10, 0, 0, 2.55],
    'H': [-3.20, 6.04, 0, 7.85, 13.69, 1, 7.60, 0.32, 12.84, 155.20, 1, 1, 2.57],
    'I': [4.50, 0.00, 0, 9.99, 21.40, 0, 6.05, 0.46, 14.77, 131.20, 0, 0, 3.08],
    'L': [3.80, 0.00, 0, 9.37, 21.40, 0, 6.01, 0.37, 14.10, 131.20, 0, 0, 2.98],
    'K': [-3.90, 10.54, 0, 5.72, 15.71, 1, 9.60, 0.47, 10.80, 146.20, 1, 0, 2.12],
    'M': [1.90, 0.00, 0, 9.83, 16.25, 0, 5.74, 0.30, 14.33, 149.20, 0, 0, 3.18],
    'F': [2.80, 0.00, 1, 8.99, 19.80, 0, 5.49, 0.31, 13.43, 165.20, 0, 0, 3.02],
    'P': [-1.60, 0.00, 0, 6.64, 17.43, 0, 6.30, 0.51, 11.19, 115.10, 0, 0, 2.46],
    'S': [-0.80, 0.00, 0, 6.93, 9.47, 1, 5.68, 0.51, 11.26, 105.10, 1, 1, 2.60],
    'T': [-0.70, 0.00, 0, 7.08, 15.77, 1, 5.60, 0.44, 11.65, 119.10, 1, 1, 2.55],
    'W': [-0.90, 0.00, 1, 8.41, 21.67, 0, 5.89, 0.31, 12.95, 204.20, 1, 0, 2.85],
    'Y': [-1.30, 10.46, 1, 8.53, 18.03, 1, 5.64, 0.42, 13.29, 181.20, 1, 1, 2.79],
    'V': [4.20, 0.00, 0, 10.38, 21.57, 0, 6.00, 0.39, 15.07, 117.10, 0, 0, 3.21],
}


def compute_manual_features(sequences, max_len=6):
    pad_char = 'A'
    weights = np.array(
        [0.12, 0.12, 0.12, 0.12, 0.08, 0.08, 0.08, 0.08, 0.08, 0.03, 0.03, 0.03, 0.03],
        dtype=np.float32,
    )
    keys = list(aa_features.keys())
    mat = np.asarray([aa_features[k] for k in keys], dtype=np.float32)
    aa_weighted = {k: (mat[i] * weights).astype(np.float32) for i, k in enumerate(keys)}

    feats = []
    for seq in sequences:
        seq = clean_seq(str(seq))[:max_len].ljust(max_len, pad_char)
        v = []
        for aa in seq:
            aa_f = aa_weighted.get(aa, aa_weighted[pad_char])
            v.extend(aa_f.tolist())
        feats.append(v)

    return np.asarray(feats, dtype=np.float32)


def _safe_value(value, default=0.0):
    if value is None:
        return float(default)
    if isinstance(value, float) and math.isnan(value):
        return float(default)
    return float(value)


def compute_ph_features(sequence, ph):
    seq = clean_seq(str(sequence))
    pi = estimate_pi(seq)
    delta_pi = float(ph) - float(pi) if not math.isnan(pi) else 0.0
    hp_seq = seq_to_hp(seq)
    hp_switch = hp_switch_freq(seq)

    n_term_charge = charge_basic(ph, PKA_NTERM)
    c_term_charge = charge_acidic(ph, PKA_CTERM)
    acidic_charge = sum(charge_acidic(ph, PKA_ACIDIC[aa]) for aa in seq if aa in PKA_ACIDIC)
    basic_charge = sum(charge_basic(ph, PKA_BASIC[aa]) for aa in seq if aa in PKA_BASIC)

    seq_len = max(len(seq), 1)
    hydrophobic_fraction = sum(1 for aa in seq if aa in HYDRO_SET) / seq_len
    aromatic_fraction = sum(1 for aa in seq if aa in AROM_SET) / seq_len
    acidic_fraction = sum(1 for aa in seq if aa in PKA_ACIDIC) / seq_len
    basic_fraction = sum(1 for aa in seq if aa in PKA_BASIC) / seq_len

    features = [
        _safe_value(net_charge(seq, ph)),
        _safe_value(pi),
        _safe_value(abs(delta_pi)),
        _safe_value(delta_pi),
        _safe_value(n_term_charge),
        _safe_value(c_term_charge),
        _safe_value(acidic_charge),
        _safe_value(basic_charge),
        _safe_value(avg_hydrophobicity(seq)),
        _safe_value(aromatic_density(seq)),
        _safe_value(tpsa_approx(seq)),
        _safe_value(hydro_entropy(seq)),
        _safe_value(hp_switch['freq']),
        _safe_value(hp_switch['count']),
        _safe_value(max_cluster_length(seq, HYDRO_SET)),
        _safe_value(len(seq)),
        _safe_value(hydrophobic_fraction),
        _safe_value(aromatic_fraction),
        _safe_value(acidic_fraction),
        _safe_value(basic_fraction),
    ]
    features.extend(1.0 if c == 'H' else 0.0 for c in hp_seq[:6].ljust(6, 'P'))
    return np.asarray(features, dtype=np.float32)


def build_ph_feature_matrix(sequences, ph_values):
    if len(sequences) != len(ph_values):
        raise ValueError("sequences 与 ph_values 数量不一致。")
    rows = [compute_ph_features(seq, ph) for seq, ph in zip(sequences, ph_values)]
    return np.asarray(rows, dtype=np.float32)


def get_mul_protein_features(sequences, actual_ph=5):
    ph_values = list(range(5, 5 + int(actual_ph)))
    mul_protein_outputs = []
    for sequence in sequences:
        seq = clean_seq(str(sequence))
        pi = estimate_pi(seq)
        hp_sequence = seq_to_hp(seq)
        hp_switch = hp_switch_freq(seq)

        charges = [net_charge(seq, ph_value) for ph_value in ph_values]
        dphs = [(ph_value - pi) if not math.isnan(pi) else 0.0 for ph_value in ph_values]

        features = [
            _safe_value(avg_hydrophobicity(seq)),
            _safe_value(pi),
            _safe_value(tpsa_approx(seq)),
            _safe_value(aromatic_density(seq)),
        ]
        features.extend(1.0 if c == 'H' else 0.0 for c in hp_sequence[:6].ljust(6, 'P'))
        features.extend(_safe_value(v) for v in charges)
        features.extend(_safe_value(v) for v in dphs)
        features.extend([
            _safe_value(hydro_entropy(seq)),
            _safe_value(hp_switch['freq']),
            _safe_value(max_cluster_length(seq, HYDRO_SET)),
            _safe_value(hydro_entropy(seq) * hp_switch['freq']),
        ])
        mul_protein_outputs.append(features)

    if not mul_protein_outputs:
        return np.zeros((0, 1), dtype=np.float32)
    return np.asarray(mul_protein_outputs, dtype=np.float32)
