import copy
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from md_models import MDPretrainModel
from scaler import GroupScaler
from utils import load_pickle, save_json, save_pickle


class MDTargetStandardizer:
    def __init__(self, mean=None, scale=None, method='zscore'):
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float32)
        self.scale = None if scale is None else np.asarray(scale, dtype=np.float32)
        self.method = str(method)

    def fit(self, targets):
        targets = np.asarray(targets, dtype=np.float32)
        if self.method == 'robust':
            self.mean = np.nanmedian(targets, axis=0).astype(np.float32)
            q75 = np.nanpercentile(targets, 75.0, axis=0).astype(np.float32)
            q25 = np.nanpercentile(targets, 25.0, axis=0).astype(np.float32)
            self.scale = (q75 - q25).astype(np.float32)
        else:
            self.mean = np.nanmean(targets, axis=0).astype(np.float32)
            self.scale = np.nanstd(targets, axis=0).astype(np.float32)
        self.scale = np.where(self.scale < 1e-6, 1.0, self.scale).astype(np.float32)
        return self

    def transform(self, targets):
        targets = np.asarray(targets, dtype=np.float32)
        return ((targets - self.mean.reshape(1, -1)) / self.scale.reshape(1, -1)).astype(np.float32)

    def inverse_transform(self, targets):
        targets = np.asarray(targets, dtype=np.float32)
        return (targets * self.scale.reshape(1, -1) + self.mean.reshape(1, -1)).astype(np.float32)


class MDPretrainDataset(Dataset):
    def __init__(self, inputs, targets_scaled, target_mask):
        self.inputs = torch.tensor(inputs, dtype=torch.float32)
        self.targets = torch.tensor(targets_scaled, dtype=torch.float32)
        self.target_mask = torch.tensor(target_mask.astype(np.float32), dtype=torch.float32)

        n = self.inputs.shape[0]
        if self.targets.shape[0] != n or self.target_mask.shape[0] != n:
            raise ValueError("inputs / targets / target_mask 样本数不一致。")

    def __len__(self):
        return self.inputs.shape[0]

    def __getitem__(self, i):
        return self.inputs[i], self.targets[i], self.target_mask[i]


def build_md_input_matrices(raw_groups, train_idx, val_idx, alphas=None):
    if alphas is None:
        alphas = {'esm': 0.7, 'manual': 0.3}
    scaler = GroupScaler(alphas=alphas)
    groups_train = {name: values[train_idx] for name, values in raw_groups.items()}
    groups_val = {name: values[val_idx] for name, values in raw_groups.items()}
    scaler.fit(groups_train)
    X_train = scaler.transform(groups_train)
    X_val = scaler.transform(groups_val)
    return scaler, X_train, X_val


def prepare_md_targets(targets, train_idx, val_idx, scaling_method='zscore'):
    targets = np.asarray(targets, dtype=np.float32)
    scaler = MDTargetStandardizer(method=scaling_method).fit(targets[train_idx])
    train_targets = scaler.transform(targets[train_idx])
    val_targets = scaler.transform(targets[val_idx])
    train_mask = np.isfinite(targets[train_idx])
    val_mask = np.isfinite(targets[val_idx])
    train_targets = np.where(train_mask, train_targets, 0.0).astype(np.float32)
    val_targets = np.where(val_mask, val_targets, 0.0).astype(np.float32)
    return scaler, train_targets, val_targets, train_mask, val_mask


def masked_weighted_huber_loss(pred, target, mask, target_weights):
    loss = F.smooth_l1_loss(pred, target, reduction='none')
    weights = mask * target_weights.reshape(1, -1)
    denom = torch.clamp(weights.sum(), min=1.0)
    return (loss * weights).sum() / denom


def _safe_corr(x, y):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if x.size < 3 or y.size < 3:
        return float('nan')
    if np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def evaluate_md_pretrain(model, loader, target_scaler, target_weights, target_columns=None, device='cpu'):
    model.eval()
    all_pred = []
    all_true = []
    all_mask = []
    total_loss = 0.0
    total_weight = 0.0

    weights_tensor = torch.tensor(target_weights, dtype=torch.float32, device=device)

    with torch.no_grad():
        for batch_x, batch_y, batch_mask in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_mask = batch_mask.to(device)
            pred = model(batch_x)
            loss = masked_weighted_huber_loss(pred, batch_y, batch_mask, weights_tensor)
            batch_weight = float((batch_mask * weights_tensor.reshape(1, -1)).sum().item())
            total_loss += float(loss.item()) * max(batch_weight, 1.0)
            total_weight += max(batch_weight, 1.0)

            all_pred.append(pred.cpu().numpy())
            all_true.append(batch_y.cpu().numpy())
            all_mask.append(batch_mask.cpu().numpy())

    pred_scaled = np.vstack(all_pred)
    true_scaled = np.vstack(all_true)
    mask = np.vstack(all_mask).astype(bool)
    pred = target_scaler.inverse_transform(pred_scaled)
    true = target_scaler.inverse_transform(true_scaled)

    corrs = []
    per_target_corr = {}
    for i in range(pred.shape[1]):
        valid = mask[:, i]
        corr = _safe_corr(pred[valid, i], true[valid, i])
        if np.isfinite(corr):
            corrs.append(corr)
        key = target_columns[i] if target_columns is not None and i < len(target_columns) else f'target_{i}'
        per_target_corr[key] = float(corr) if np.isfinite(corr) else None

    return {
        'val_loss': float(total_loss / max(total_weight, 1.0)),
        'mean_corr': float(np.mean(corrs)) if corrs else float('nan'),
        'num_corr_targets': int(len(corrs)),
        'per_target_corr': per_target_corr,
    }


def train_md_pretrain_model(
    model,
    train_loader,
    val_loader,
    target_scaler,
    target_weights,
    target_columns=None,
    num_epochs=100,
    lr=1e-3,
    patience=15,
    device='cpu',
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    weights_tensor = torch.tensor(target_weights, dtype=torch.float32, device=device)

    best_score = None
    best_state = None
    best_metrics = None
    patience_counter = 0

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        total_weight = 0.0

        for batch_x, batch_y, batch_mask in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_mask = batch_mask.to(device)

            optimizer.zero_grad()
            pred = model(batch_x)
            loss = masked_weighted_huber_loss(pred, batch_y, batch_mask, weights_tensor)
            loss.backward()
            optimizer.step()

            batch_weight = float((batch_mask * weights_tensor.reshape(1, -1)).sum().item())
            total_loss += float(loss.item()) * max(batch_weight, 1.0)
            total_weight += max(batch_weight, 1.0)

        train_loss = total_loss / max(total_weight, 1.0)
        val_metrics = evaluate_md_pretrain(
            model,
            val_loader,
            target_scaler=target_scaler,
            target_weights=target_weights,
            target_columns=target_columns,
            device=device,
        )

        print(
            f"Epoch {epoch:03d} | md_train_loss {train_loss:.4f} | "
            f"md_val_loss {val_metrics['val_loss']:.4f} | md_val_mean_corr {val_metrics['mean_corr']:.4f}"
        )

        score = (-val_metrics['val_loss'], val_metrics['mean_corr'])
        if best_score is None or score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = dict(val_metrics)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, (best_metrics or {})


def encode_md_prior(encoder, inputs, batch_size=256, device='cpu'):
    encoder.eval()
    inputs = np.asarray(inputs, dtype=np.float32)
    latents = []
    with torch.no_grad():
        for start in range(0, inputs.shape[0], batch_size):
            batch = torch.tensor(inputs[start:start + batch_size], dtype=torch.float32, device=device)
            latents.append(encoder(batch).cpu().numpy())
    return np.vstack(latents).astype(np.float32)


def load_md_prior_bundle(bundle_dir, device='cpu'):
    model_path = os.path.join(bundle_dir, 'model.pt')
    scaler_path = os.path.join(bundle_dir, 'input_scaler.pkl')
    target_scaler_path = os.path.join(bundle_dir, 'target_scaler.pkl')
    meta_path = os.path.join(bundle_dir, 'meta.json')

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"未找到 MD prior 模型: {model_path}")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"未找到 MD prior 输入 scaler: {scaler_path}")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"未找到 MD prior meta: {meta_path}")

    import json

    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    model = MDPretrainModel(
        input_dim=int(meta['input_dim']),
        target_dim=int(meta['target_dim']),
        encoder_hidden=int(meta['encoder_hidden']),
        latent_dim=int(meta['latent_dim']),
        head_hidden=int(meta['head_hidden']),
        dropout=float(meta['dropout']),
    ).to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    bundle = {
        'model': model,
        'encoder': model.encoder,
        'input_scaler': load_pickle(scaler_path),
        'meta': meta,
    }
    if os.path.exists(target_scaler_path):
        bundle['target_scaler'] = load_pickle(target_scaler_path)
    return bundle


def build_md_prior_from_groups(raw_groups, bundle, batch_size=256, device='cpu'):
    input_groups = bundle['meta'].get('input_groups', ['esm', 'manual'])
    groups = {name: raw_groups[name] for name in input_groups}
    inputs = bundle['input_scaler'].transform(groups)
    return encode_md_prior(bundle['encoder'], inputs, batch_size=batch_size, device=device)


def save_md_prior_bundle(
    out_dir,
    model,
    input_scaler,
    target_scaler,
    meta,
):
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out_dir, 'model.pt'))
    save_pickle(input_scaler, os.path.join(out_dir, 'input_scaler.pkl'))
    save_pickle(target_scaler, os.path.join(out_dir, 'target_scaler.pkl'))
    save_json(meta, os.path.join(out_dir, 'meta.json'))
