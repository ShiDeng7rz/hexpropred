import esm
import numpy as np
import torch

_ESM_MODELS = {}


def _normalize_device(device):
    if device is None:
        return 'cpu'
    return str(torch.device(device))


def _get_esm_model(device='cpu'):
    device = _normalize_device(device)
    if device not in _ESM_MODELS:
        model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        model.eval().to(device)
        _ESM_MODELS[device] = (model, alphabet)
    return _ESM_MODELS[device]


def get_esm_embeddings(sequences, pooling_strategy='mean', batch_size=16, device='cpu'):
    device = _normalize_device(device)
    model, alphabet = _get_esm_model(device=device)
    batch_converter = alphabet.get_batch_converter()

    sequence_embeddings = []
    for i in range(0, len(sequences), batch_size):
        batch_seqs = sequences[i:i + batch_size]
        batch_data = [(str(j), seq) for j, seq in enumerate(batch_seqs)]
        _, batch_strs, batch_tokens = batch_converter(batch_data)
        batch_tokens = batch_tokens.to(device)
        with torch.no_grad():
            results = model(batch_tokens, repr_layers=[model.num_layers], return_contacts=False)
        token_reps = results["representations"][model.num_layers]
        for idx, seq in enumerate(batch_strs):
            if pooling_strategy == 'mean':
                seq_len = len(seq)
                seq_emb = token_reps[idx, 1:seq_len + 1].mean(dim=0)
            elif pooling_strategy == 'cls':
                seq_emb = token_reps[idx, 0]
            else:
                raise ValueError(f"Unsupported pooling_strategy: {pooling_strategy}")
            sequence_embeddings.append(seq_emb.cpu().numpy())
    return np.asarray(sequence_embeddings, dtype=np.float32)
