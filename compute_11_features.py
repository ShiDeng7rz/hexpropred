import math
# 20AA Kyte-Doolittle 疏水性（用于平均疏水性）
KD_HYDRO = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
}

# 疏水集合 H（HP 模式用）
HYDRO_SET = {"A", "V", "L", "I", "M", "F", "W", "Y", "C"}

# 芳香集合（F/W/Y）
AROM_SET = {"F", "W", "Y"}

# 简化版 per-residue HBD / HBA，用于 TPSA 近似
HBD = {
    'A': 0, 'R': 1, 'N': 1, 'D': 1, 'C': 1, 'Q': 1, 'E': 1, 'G': 0, 'H': 1,
    'I': 0, 'L': 0, 'K': 1, 'M': 0, 'F': 0, 'P': 0, 'S': 1, 'T': 1, 'W': 1, 'Y': 1, 'V': 0
}
HBA = {
    'A': 0, 'R': 1, 'N': 1, 'D': 1, 'C': 1, 'Q': 1, 'E': 1, 'G': 0, 'H': 1,
    'I': 0, 'L': 0, 'K': 1, 'M': 1, 'F': 0, 'P': 0, 'S': 1, 'T': 1, 'W': 1, 'Y': 1, 'V': 0
}

# pKa 参数（近似常用值）
PKA_NTERM = 8.0
PKA_CTERM = 3.1
PKA_ACIDIC = {'D': 3.9, 'E': 4.3, 'C': 8.3, 'Y': 10.1}
PKA_BASIC = {'H': 6.0, 'K': 10.5, 'R': 12.5}


def clean_seq(raw):
    return ''.join(filter(str.isalpha, raw.upper()))


def charge_acidic(ph, pka):
    frac_deprot = 1.0 / (1.0 + 10 ** (pka - ph))
    return -frac_deprot


def charge_basic(ph, pka):
    frac_prot = 1.0 / (1.0 + 10 ** (ph - pka))
    return frac_prot


def net_charge(seq, ph):
    seq = clean_seq(seq)
    if not seq:
        return 0.0

    q_n = charge_basic(ph, PKA_NTERM)
    q_c = charge_acidic(ph, PKA_CTERM)

    q_side = 0.0
    for aa in seq:
        if aa in PKA_ACIDIC:
            q_side += charge_acidic(ph, PKA_ACIDIC[aa])
        elif aa in PKA_BASIC:
            q_side += charge_basic(ph, PKA_BASIC[aa])

    return q_n + q_c + q_side


def estimate_pi(seq):
    seq = clean_seq(seq)
    if not seq:
        return float('nan')

    low, high = 0.0, 14.0
    f_low = net_charge(seq, low)
    f_high = net_charge(seq, high)
    if f_low * f_high > 0:
        return float('nan')  # 未跨零

    for _ in range(60):
        mid = 0.5 * (low + high)
        f_mid = net_charge(seq, mid)
        if abs(f_mid) < 1e-6:
            return mid
        if f_low * f_mid > 0:
            low, f_low = mid, f_mid
        else:
            high, f_high = mid, f_mid

    return 0.5 * (low + high)


def gen_ph_list(start, end, step):
    if step <= 0:
        return []
    out = []
    p = start
    while p <= end:
        out.append(round(p, 3))
        p += step
    return out


def avg_hydrophobicity(seq):
    seq = clean_seq(seq)
    if not seq:
        return 0
    sum_ = 0
    n = 0
    for aa in seq:
        if aa in KD_HYDRO:
            sum_ += KD_HYDRO[aa]
            n += 1
    return sum_ / n if n else 0


def seq_to_hp(seq):
    seq = clean_seq(seq)
    hp = ""
    for aa in seq:
        hp += "H" if aa in HYDRO_SET else "P"
    return hp


def tpsa_approx(seq):
    seq = clean_seq(seq)
    sum_ = 0
    for aa in seq:
        hbd = HBD.get(aa, 0)
        hba = HBA.get(aa, 0)
        sum_ += hbd + hba
    return sum_


def aromatic_density(seq):
    seq = clean_seq(seq)
    L = len(seq)
    D = 0.0
    for i in range(L):
        if seq[i] not in AROM_SET:
            continue
        for j in range(i + 1, L):
            if seq[j] not in AROM_SET:
                continue
            D += 1.0 / abs(j - i)
    return D


def hydro_entropy(seq):
    seq = clean_seq(seq)
    L = len(seq)
    if not L:
        return 0.0
    counts = {aa: 0 for aa in HYDRO_SET}
    for aa in seq:
        if aa in HYDRO_SET:
            counts[aa] += 1
    S = 0.0
    for aa in HYDRO_SET:
        n = counts[aa]
        if n > 0:
            p = n / L
            S -= p * math.log(p)  # ln
    return S


def hp_switch_freq(seq):
    hp = seq_to_hp(seq)
    L = len(hp)
    if L <= 1:
        return {'freq': 0, 'count': 0, 'pairs': 0, 'hpSeq': hp}
    cnt = 0
    for i in range(L - 1):
        if hp[i] != hp[i + 1]:
            cnt += 1
    return {'freq': cnt / (L - 1), 'count': cnt, 'pairs': L - 1, 'hpSeq': hp}


def max_cluster_length(seq, set_chars):
    seq = clean_seq(seq)
    max_len = 0
    cur = 0
    for aa in seq:
        if aa in set_chars:
            cur += 1
            if cur > max_len:
                max_len = cur
        else:
            cur = 0
    return max_len


def calculate_features(seq, ph_start, ph_end, ph_step):
    seq = clean_seq(seq)
    L = len(seq)
    if not seq:
        return "序列为空。"

    ph_list = gen_ph_list(ph_start, ph_end, ph_step)
    if not ph_list:
        return "pH 步长必须大于 0。"

    avg_hydro = avg_hydrophobicity(seq)
    pi = estimate_pi(seq)
    hp_seq = seq_to_hp(seq)
    tpsa_val = tpsa_approx(seq)
    charge_rows = [{'pH': pH, 'charge': net_charge(seq, pH), 'dpH': pH - pi if not math.isnan(pi) else float('nan')} for pH in ph_list]
    arom_d = aromatic_density(seq)
    sh = hydro_entropy(seq)
    hp_info = hp_switch_freq(seq)
    max_hydro_cluster = max_cluster_length(seq, HYDRO_SET)
    composite = sh * hp_info['freq']

    features = {
        'sequence': seq,
        'length': L,
        'avg_hydrophobicity': round(avg_hydro, 4),
        'pi': round(pi, 4) if not math.isnan(pi) else None,
        'hp_sequence': hp_seq,
        'tpsa_approx': tpsa_val,
        'charge_rows': [{'pH': row['pH'], 'charge': round(row['charge'], 4), 'dpH': round(row['dpH'], 4) if not math.isnan(row['dpH']) else None} for row in charge_rows],
        'aromatic_density': round(arom_d, 6),
        'hydro_entropy': round(sh, 6),
        'hp_switch_frequency': round(hp_info['freq'], 6),
        'max_hydro_cluster': max_hydro_cluster,
        'composite_index': round(composite, 6)
    }

    return features