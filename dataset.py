import numpy as np
import torch
from torch.utils.data import Dataset


def _to_2d_array(x):
    a = np.asarray(x)
    if a.ndim == 1:
        return a.reshape(-1, 1)
    if a.ndim == 2:
        return a
    raise ValueError(f"manual/mul features must be 1D or 2D arrays, but got ndim={a.ndim}")


def combine_features(esm_embeddings, manual_features, mul_protein_features=None, dtype=np.float32):
    esm = np.asarray(esm_embeddings)
    manual = _to_2d_array(manual_features)
    parts = [esm.astype(dtype), manual.astype(dtype)]
    if mul_protein_features is not None:
        mul = _to_2d_array(mul_protein_features)
        parts.append(mul.astype(dtype))
    n = parts[0].shape[0]
    for p in parts:
        if p.shape[0] != n:
            raise ValueError(f"Sample count mismatch: expected {n}, got {p.shape[0]}")
    X = np.hstack(parts)
    return X


class MultiGroupDataset(Dataset):
    def __init__(self, groups, labels, concat):
        self.groups = {k: torch.tensor(v, dtype=torch.float32) for k, v in groups.items()}
        self.concat = torch.tensor(concat, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.keys = list(self.groups.keys())

    def __len__(self):
        return self.labels.shape[0]

    def __getitem__(self, i):
        g = {k: self.groups[k][i] for k in self.keys}
        g['concat'] = self.concat[i]
        y = self.labels[i]
        return g, y


class ConditionalGelDataset(Dataset):
    def __init__(self, esm_features, manual_features, ph_features, ph_values, labels, md_features=None):
        self.esm_features = torch.tensor(esm_features, dtype=torch.float32)
        self.manual_features = torch.tensor(manual_features, dtype=torch.float32)
        self.ph_features = torch.tensor(ph_features, dtype=torch.float32)
        self.ph_values = torch.tensor(ph_values, dtype=torch.float32).reshape(-1, 1)
        self.labels = torch.tensor(labels, dtype=torch.float32).reshape(-1, 1)
        self.md_features = None if md_features is None else torch.tensor(md_features, dtype=torch.float32)

        n = self.labels.shape[0]
        check_items = {
            'esm_features': self.esm_features,
            'manual_features': self.manual_features,
            'ph_features': self.ph_features,
            'ph_values': self.ph_values,
        }
        if self.md_features is not None:
            check_items['md_features'] = self.md_features

        for name, value in check_items.items():
            if value.shape[0] != n:
                raise ValueError(f"{name} 样本数与 labels 不一致。")

    def __len__(self):
        return self.labels.shape[0]

    def __getitem__(self, i):
        x = {
            'esm': self.esm_features[i],
            'manual': self.manual_features[i],
            'ph_feats': self.ph_features[i],
            'ph_value': self.ph_values[i],
        }
        if self.md_features is not None:
            x['md'] = self.md_features[i]
        return x, self.labels[i]
