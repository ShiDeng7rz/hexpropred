import copy

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.optim.lr_scheduler import CosineAnnealingLR

device = 'cpu'


def compute_pos_weight_from_labels(labels):
    lab = np.asarray(labels, dtype=np.float32)
    if lab.ndim == 1:
        lab = lab.reshape(-1, 1)

    pos = lab.sum(axis=0)
    neg = lab.shape[0] - pos
    pos_weight = []
    for p, n in zip(pos.tolist(), neg.tolist()):
        pos_weight.append(float(n / (p + 1e-9)))
    return torch.tensor(pos_weight, dtype=torch.float32, device=device)


def _move_batch_to_device(batch_x):
    for key in batch_x:
        batch_x[key] = batch_x[key].to(device)
    return batch_x


def _forward_model(model, batch_x):
    if 'ph_feats' in batch_x:
        return model(
            batch_x['esm'],
            batch_x['manual'],
            batch_x['ph_feats'],
            batch_x['ph_value'],
            batch_x.get('md'),
        )
    return model(batch_x['esm'], batch_x['manual'], batch_x['protein'])


def eval_logits(model, loader):
    model.eval()
    all_probs, all_true = [], []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = _move_batch_to_device(batch_x)
            logits = _forward_model(model, batch_x)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            all_probs.append(probs)
            all_true.append(batch_y.numpy().astype(np.float32))
    return np.vstack(all_probs), np.vstack(all_true)


def compute_metrics(probs, true, thresholds):
    probs = np.asarray(probs, dtype=np.float32)
    true = np.asarray(true, dtype=np.int32)
    thresholds = np.asarray(thresholds, dtype=np.float32).reshape(-1)

    if thresholds.size == 1:
        preds = (probs > thresholds[0]).astype(int)
    else:
        preds = (probs > thresholds.reshape(1, -1)).astype(int)

    per_p = precision_score(true, preds, average=None, zero_division=0)
    per_r = recall_score(true, preds, average=None, zero_division=0)
    per_f = f1_score(true, preds, average=None, zero_division=0)
    macro_p = precision_score(true, preds, average='macro', zero_division=0)
    macro_r = recall_score(true, preds, average='macro', zero_division=0)
    macro_f = f1_score(true, preds, average='macro', zero_division=0)
    sample_acc = np.mean((true == preds).all(axis=1))
    out = {
        'macro_prec': macro_p,
        'macro_rec': macro_r,
        'macro_f1': macro_f,
        'sample_acc': sample_acc,
    }
    if true.shape[1] > 1:
        for i in range(true.shape[1]):
            out[f'pH{5 + i}_prec'] = per_p[i]
            out[f'pH{5 + i}_rec'] = per_r[i]
            out[f'pH{5 + i}_f1'] = per_f[i]
        try:
            out['macro_auroc'] = roc_auc_score(true, probs, average='macro')
        except Exception:
            out['macro_auroc'] = float('nan')
        try:
            out['macro_auprc'] = average_precision_score(true, probs, average='macro')
        except Exception:
            out['macro_auprc'] = float('nan')
    return out


def compute_binary_metrics(probs, true, threshold=0.5, ph_values=None):
    probs = np.asarray(probs, dtype=np.float32).reshape(-1)
    true = np.asarray(true, dtype=np.int32).reshape(-1)
    preds = (probs >= float(threshold)).astype(np.int32)

    out = {
        'precision': precision_score(true, preds, zero_division=0),
        'recall': recall_score(true, preds, zero_division=0),
        'f1': f1_score(true, preds, zero_division=0),
        'accuracy': float(np.mean(preds == true)),
        'mcc': float(matthews_corrcoef(true, preds)) if len(np.unique(true)) > 1 else float('nan'),
        'positive_rate_true': float(true.mean()) if true.size else float('nan'),
        'positive_rate_pred': float(preds.mean()) if preds.size else float('nan'),
    }
    try:
        out['auroc'] = roc_auc_score(true, probs)
    except Exception:
        out['auroc'] = float('nan')
    try:
        out['auprc'] = average_precision_score(true, probs)
    except Exception:
        out['auprc'] = float('nan')

    if ph_values is not None:
        ph_values = np.asarray(ph_values).reshape(-1)
        for ph in sorted(np.unique(ph_values)):
            mask = ph_values == ph
            if not np.any(mask):
                continue
            y_ph = true[mask]
            p_ph = probs[mask]
            pred_ph = preds[mask]
            suffix = str(int(ph)) if float(ph).is_integer() else str(ph)
            out[f'pH{suffix}_support'] = int(mask.sum())
            out[f'pH{suffix}_precision'] = precision_score(y_ph, pred_ph, zero_division=0)
            out[f'pH{suffix}_recall'] = recall_score(y_ph, pred_ph, zero_division=0)
            out[f'pH{suffix}_f1'] = f1_score(y_ph, pred_ph, zero_division=0)
            out[f'pH{suffix}_mcc'] = (
                float(matthews_corrcoef(y_ph, pred_ph)) if len(np.unique(y_ph)) > 1 else float('nan')
            )
            try:
                out[f'pH{suffix}_auroc'] = roc_auc_score(y_ph, p_ph)
            except Exception:
                out[f'pH{suffix}_auroc'] = float('nan')
            try:
                out[f'pH{suffix}_auprc'] = average_precision_score(y_ph, p_ph)
            except Exception:
                out[f'pH{suffix}_auprc'] = float('nan')
    return out


def train_model(model, train_loader, val_loader, num_epochs=100, lr=1e-3, patience=7, labels=None, ph_values=None):
    if labels is None:
        raise ValueError("train_model 需要传入 labels 以计算 pos_weight")

    pos_weight = compute_pos_weight_from_labels(labels)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(num_epochs, 1))

    best_score = -np.inf
    best_weights = None
    patience_counter = 0

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        total_samples = 0

        for batch_x, batch_y in train_loader:
            batch_x = _move_batch_to_device(batch_x)
            batch_y = batch_y.to(device).float()

            optimizer.zero_grad()
            outputs = _forward_model(model, batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_y.size(0)
            total_samples += batch_y.size(0)

        scheduler.step()
        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        val_probs, val_true = eval_logits(model, val_loader)

        if val_true.shape[1] == 1:
            metrics = compute_binary_metrics(val_probs, val_true, threshold=0.5, ph_values=ph_values)
            score = metrics.get('mcc', float('-inf'))
            score_name = 'val_mcc@0.5'
        else:
            metrics = compute_metrics(val_probs, val_true, thresholds=np.array([0.5], dtype=np.float32))
            score = metrics.get('macro_prec', float('-inf'))
            score_name = 'val_macroPrec@0.5'

        print(f"Epoch {epoch:03d} | train_loss {avg_loss:.4f} | {score_name} {score:.4f}")

        if score > best_score:
            best_score = score
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    return model


def find_best_thresholds(probs, y, num_steps=200, min_pos=1):
    probs = np.asarray(probs, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32)
    if probs.ndim == 1:
        probs = probs.reshape(-1, 1)
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    n_classes = probs.shape[1]
    best_thresholds = np.zeros(n_classes, dtype=np.float32)

    for i in range(n_classes):
        best_prec = -1.0
        best_t = 0.5
        thresholds = np.linspace(0, 1, num_steps)
        for t in thresholds:
            preds = (probs[:, i] > t).astype(int)
            n_pred_pos = preds.sum()
            if n_pred_pos < min_pos:
                continue
            prec = precision_score(y[:, i], preds, zero_division=0)
            if prec > best_prec:
                best_prec = prec
                best_t = t
        best_thresholds[i] = best_t
    return best_thresholds
