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


def _resolve_device(device):
    if device is None:
        return torch.device('cpu')
    return torch.device(device)


def _infer_model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device('cpu')


def compute_pos_weight_from_labels(labels, device='cpu'):
    lab = np.asarray(labels, dtype=np.float32)
    if lab.ndim == 1:
        lab = lab.reshape(-1, 1)

    pos = lab.sum(axis=0)
    neg = lab.shape[0] - pos
    pos_weight = []
    for p, n in zip(pos.tolist(), neg.tolist()):
        pos_weight.append(float(n / (p + 1e-9)))
    return torch.tensor(pos_weight, dtype=torch.float32, device=_resolve_device(device))


def _move_batch_to_device(batch_x, device):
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


def eval_logits(model, loader, device=None):
    device = _resolve_device(device) if device is not None else _infer_model_device(model)
    model.eval()
    all_probs, all_true = [], []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = _move_batch_to_device(batch_x, device)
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
    return compute_binary_metrics_from_preds(probs, true, preds, ph_values=ph_values)


def compute_binary_metrics_from_preds(probs, true, preds, ph_values=None):
    probs = np.asarray(probs, dtype=np.float32).reshape(-1)
    true = np.asarray(true, dtype=np.int32).reshape(-1)
    preds = np.asarray(preds, dtype=np.int32).reshape(-1)

    out = {
        'precision': precision_score(true, preds, zero_division=0),
        'recall': recall_score(true, preds, zero_division=0),
        'f1': f1_score(true, preds, zero_division=0),
        'accuracy': float(np.mean(preds == true)),
        'mcc': float(matthews_corrcoef(true, preds)) if len(np.unique(true)) > 1 else float('nan'),
        'positive_rate_true': float(true.mean()) if true.size else float('nan'),
        'positive_rate_pred': float(preds.mean()) if preds.size else float('nan'),
        'positive_count_true': int(true.sum()) if true.size else 0,
        'positive_count_pred': int(preds.sum()) if preds.size else 0,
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


def compute_topk_binary_metrics(probs, true, k=5, ph_values=None):
    probs = np.asarray(probs, dtype=np.float32).reshape(-1)
    true = np.asarray(true, dtype=np.int32).reshape(-1)
    n = int(probs.size)
    k = int(max(0, min(int(k), n)))

    preds = np.zeros(n, dtype=np.int32)
    cutoff = float('nan')
    if k > 0:
        order = np.argsort(-probs, kind='mergesort')
        chosen = order[:k]
        preds[chosen] = 1
        cutoff = float(probs[chosen[-1]])

    out = compute_binary_metrics_from_preds(probs, true, preds, ph_values=ph_values)
    out['topk'] = k
    out['score_cutoff'] = cutoff
    return out


def _safe_metric_value(value, default=float('-inf')):
    if value is None:
        return float(default)
    try:
        if np.isnan(value):
            return float(default)
    except TypeError:
        pass
    return float(value)


def resolve_min_positive_predictions(num_samples, min_pos=1, min_pos_rate=0.0):
    num_samples = int(num_samples)
    min_pos = max(int(min_pos), 0)
    min_from_rate = int(np.ceil(float(min_pos_rate) * max(num_samples, 0)))
    return max(min_pos, min_from_rate)


def build_binary_selection_key(metrics, metric='mcc', threshold=None):
    metric = str(metric).lower()
    precision = _safe_metric_value(metrics.get('precision'))
    recall = _safe_metric_value(metrics.get('recall'))
    f1 = _safe_metric_value(metrics.get('f1'))
    mcc = _safe_metric_value(metrics.get('mcc'))
    pred_count = _safe_metric_value(metrics.get('positive_count_pred'), default=float('inf'))
    threshold_value = _safe_metric_value(threshold, default=0.0)

    if metric == 'precision':
        return (precision, recall, mcc, f1, -pred_count, threshold_value)
    if metric == 'recall':
        return (recall, precision, mcc, f1, -pred_count, threshold_value)
    if metric == 'f1':
        return (f1, precision, recall, mcc, -pred_count, threshold_value)
    if metric == 'mcc':
        return (mcc, precision, recall, f1, -pred_count, threshold_value)
    raise ValueError(f"Unsupported threshold metric: {metric}")


def build_ranking_selection_key(metrics, metric='auprc'):
    metric = str(metric).lower()
    auprc = _safe_metric_value(metrics.get('auprc'))
    auroc = _safe_metric_value(metrics.get('auroc'))
    precision = _safe_metric_value(metrics.get('precision'))
    recall = _safe_metric_value(metrics.get('recall'))
    mcc = _safe_metric_value(metrics.get('mcc'))

    if metric == 'auprc':
        return (auprc, precision, mcc, recall, auroc)
    if metric == 'auroc':
        return (auroc, precision, mcc, recall, auprc)
    raise ValueError(f"Unsupported ranking metric: {metric}")


def build_threshold_sweep(probs, true, thresholds, ph_values=None):
    sweep = []
    for threshold in thresholds:
        metrics = compute_binary_metrics(probs, true, threshold=float(threshold), ph_values=ph_values)
        sweep.append({
            'threshold': float(threshold),
            'precision': float(metrics.get('precision', float('nan'))),
            'recall': float(metrics.get('recall', float('nan'))),
            'f1': float(metrics.get('f1', float('nan'))),
            'mcc': float(metrics.get('mcc', float('nan'))),
            'auroc': float(metrics.get('auroc', float('nan'))),
            'auprc': float(metrics.get('auprc', float('nan'))),
            'positive_rate_pred': float(metrics.get('positive_rate_pred', float('nan'))),
            'positive_count_pred': int(metrics.get('positive_count_pred', 0)),
        })
    return sweep


def build_topk_sweep(probs, true, ks, ph_values=None):
    sweep = []
    probs = np.asarray(probs, dtype=np.float32).reshape(-1)
    n = int(probs.size)
    clean_ks = []
    for k in ks:
        k_int = int(k)
        if k_int <= 0:
            continue
        clean_ks.append(min(k_int, n))

    for k in sorted(set(clean_ks)):
        metrics = compute_topk_binary_metrics(probs, true, k=k, ph_values=ph_values)
        sweep.append({
            'topk': int(k),
            'score_cutoff': float(metrics.get('score_cutoff', float('nan'))),
            'precision': float(metrics.get('precision', float('nan'))),
            'recall': float(metrics.get('recall', float('nan'))),
            'f1': float(metrics.get('f1', float('nan'))),
            'mcc': float(metrics.get('mcc', float('nan'))),
            'auroc': float(metrics.get('auroc', float('nan'))),
            'auprc': float(metrics.get('auprc', float('nan'))),
            'positive_rate_pred': float(metrics.get('positive_rate_pred', float('nan'))),
            'positive_count_pred': int(metrics.get('positive_count_pred', 0)),
        })
    return sweep


def select_binary_operating_point(
    probs,
    y,
    metric='mcc',
    num_steps=200,
    min_pos=1,
    min_pos_rate=0.0,
    ph_values=None,
):
    probs = np.asarray(probs, dtype=np.float32).reshape(-1, 1)
    y = np.asarray(y, dtype=np.int32).reshape(-1, 1)

    required_min_pos = resolve_min_positive_predictions(
        num_samples=probs.shape[0],
        min_pos=min_pos,
        min_pos_rate=min_pos_rate,
    )
    thresholds = np.linspace(0, 1, num_steps)

    best = None
    for threshold in thresholds:
        metrics = compute_binary_metrics(probs, y, threshold=float(threshold), ph_values=ph_values)
        if int(metrics.get('positive_count_pred', 0)) < required_min_pos:
            continue

        key = build_binary_selection_key(metrics, metric=metric, threshold=float(threshold))
        if best is None or key > best['key']:
            best = {
                'threshold': float(threshold),
                'metrics': metrics,
                'key': key,
                'required_min_pos': required_min_pos,
            }

    if best is None:
        fallback_threshold = 0.5
        fallback_metrics = compute_binary_metrics(probs, y, threshold=fallback_threshold, ph_values=ph_values)
        return {
            'threshold': fallback_threshold,
            'metrics': fallback_metrics,
            'key': build_binary_selection_key(fallback_metrics, metric=metric, threshold=fallback_threshold),
            'required_min_pos': required_min_pos,
        }
    return best


def select_topk_operating_point(probs, y, k=5, ph_values=None):
    metrics = compute_topk_binary_metrics(probs, y, k=k, ph_values=ph_values)
    return {
        'topk': int(metrics.get('topk', k)),
        'score_cutoff': float(metrics.get('score_cutoff', float('nan'))),
        'metrics': metrics,
    }


def train_model(
    model,
    train_loader,
    val_loader,
    num_epochs=100,
    lr=1e-3,
    patience=7,
    labels=None,
    ph_values=None,
    selection_metric='mcc',
    operating_metric='precision',
    operating_mode='threshold',
    shortlist_k=5,
    fixed_threshold=None,
    threshold_steps=200,
    min_pred_pos=1,
    min_pred_pos_rate=0.0,
    device=None,
):
    if labels is None:
        raise ValueError("train_model 需要传入 labels 以计算 pos_weight")

    device = _resolve_device(device) if device is not None else _infer_model_device(model)
    pos_weight = compute_pos_weight_from_labels(labels, device=device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(num_epochs, 1))

    best_score = None
    best_weights = None
    patience_counter = 0

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        total_samples = 0

        for batch_x, batch_y in train_loader:
            batch_x = _move_batch_to_device(batch_x, device)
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
        val_probs, val_true = eval_logits(model, val_loader, device=device)

        if val_true.shape[1] == 1:
            if operating_mode == 'topk':
                operating_point = select_topk_operating_point(
                    val_probs,
                    val_true,
                    k=shortlist_k,
                    ph_values=ph_values,
                )
            else:
                if fixed_threshold is not None:
                    fixed_threshold = float(fixed_threshold)
                    operating_point = {
                        'threshold': fixed_threshold,
                        'metrics': compute_binary_metrics(
                            val_probs,
                            val_true,
                            threshold=fixed_threshold,
                            ph_values=ph_values,
                        ),
                    }
                else:
                    operating_point = select_binary_operating_point(
                        val_probs,
                        val_true,
                        metric=operating_metric,
                        num_steps=threshold_steps,
                        min_pos=min_pred_pos,
                        min_pos_rate=min_pred_pos_rate,
                        ph_values=ph_values,
                    )
            metrics = operating_point['metrics']
            threshold = float(
                operating_point.get('threshold', operating_point.get('score_cutoff', float('nan')))
            )
            selection_metric_lower = str(selection_metric).lower()
            if selection_metric_lower in {'precision', 'recall', 'f1', 'mcc'}:
                if operating_mode == 'topk':
                    score = build_binary_selection_key(metrics, metric=selection_metric_lower, threshold=threshold)
                    score_name = f"val_top{int(shortlist_k)}_{selection_metric_lower}"
                elif fixed_threshold is not None:
                    score = build_binary_selection_key(metrics, metric=selection_metric_lower, threshold=threshold)
                    score_name = f"val_{selection_metric_lower}@fixedT"
                else:
                    score = operating_point['key']
                    score_name = f"val_{selection_metric_lower}@bestT"
                score_value = _safe_metric_value(metrics.get(selection_metric_lower))
            elif selection_metric_lower in {'auprc', 'auroc'}:
                score = build_ranking_selection_key(metrics, metric=selection_metric_lower)
                score_name = f"val_{selection_metric_lower}"
                score_value = _safe_metric_value(metrics.get(selection_metric_lower))
            else:
                raise ValueError(f"Unsupported model selection metric: {selection_metric}")

            if operating_mode == 'topk':
                print(
                    f"Epoch {epoch:03d} | train_loss {avg_loss:.4f} | {score_name} "
                    f"{score_value:.4f} | top{int(shortlist_k)}_precision "
                    f"{_safe_metric_value(metrics.get('precision')):.4f} | "
                    f"cutoff {threshold:.4f} | pred_pos {int(metrics.get('positive_count_pred', 0))}"
                )
            else:
                print(
                    f"Epoch {epoch:03d} | train_loss {avg_loss:.4f} | {score_name} "
                    f"{score_value:.4f} | op_{operating_metric}@bestT "
                    f"{_safe_metric_value(metrics.get(operating_metric)):.4f} | "
                    f"threshold {threshold:.4f} | pred_pos {int(metrics.get('positive_count_pred', 0))}"
                )
        else:
            metrics = compute_metrics(val_probs, val_true, thresholds=np.array([0.5], dtype=np.float32))
            score = metrics.get('macro_prec', float('-inf'))
            score_name = 'val_macroPrec@0.5'
            print(f"Epoch {epoch:03d} | train_loss {avg_loss:.4f} | {score_name} {score:.4f}")

        if best_score is None or score > best_score:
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


def find_best_binary_threshold(probs, y, metric='mcc', num_steps=200, min_pos=1, min_pos_rate=0.0):
    operating_point = select_binary_operating_point(
        probs,
        y,
        metric=metric,
        num_steps=num_steps,
        min_pos=min_pos,
        min_pos_rate=min_pos_rate,
    )
    return float(operating_point['threshold'])
