import esm
import numpy as np
import torch

device = 'cpu'
_ESM_MODEL = None
_ESM_ALPHABET = None


def _get_esm_model():
    global _ESM_MODEL, _ESM_ALPHABET
    if _ESM_MODEL is None or _ESM_ALPHABET is None:
        _ESM_MODEL, _ESM_ALPHABET = esm.pretrained.esm2_t33_650M_UR50D()
        _ESM_MODEL.eval().to(device)
    return _ESM_MODEL, _ESM_ALPHABET


def get_esm_embeddings(sequences, pooling_strategy='mean', batch_size=16):
    model, alphabet = _get_esm_model()
    batch_converter = alphabet.get_batch_converter()

    sequence_embeddings = []
    for i in range(0, len(sequences), batch_size):
        batch_seqs = sequences[i:i + batch_size]
        batch_data = [(str(j), seq) for j, seq in enumerate(batch_seqs)]
        batch_labels, batch_strs, batch_tokens = batch_converter(batch_data)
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
            sequence_embeddings.append(seq_emb.cpu().numpy())
    return np.asarray(sequence_embeddings, dtype=np.float32)
