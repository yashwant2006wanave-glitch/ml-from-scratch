"""Small offline datasets / generators for the deep-learning experiments."""
from __future__ import annotations

import torch

PAD, BOS, EOS = 0, 1, 2  # special tokens; content symbols start at 3


def load_digits_tensors(test_size: float = 0.25, seed: int = 0):
    """sklearn's 8x8 digits (bundled with scikit-learn, no download). Returns float32/long tensors."""
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    X, y = load_digits(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X / 16.0, y, test_size=test_size, random_state=seed, stratify=y)
    f = lambda a: torch.tensor(a, dtype=torch.float32)
    l = lambda a: torch.tensor(a, dtype=torch.long)
    return f(Xtr), f(Xte), l(ytr), l(yte)


def make_seq_batch(batch: int, length: int, n_symbols: int, task: str = "reverse",
                   generator: torch.Generator | None = None):
    """Toy seq2seq data. Returns (src, tgt_in, tgt_out) with tgt_in = <bos> y, tgt_out = y <eos>."""
    src = torch.randint(3, 3 + n_symbols, (batch, length), generator=generator)
    y = src.flip(1) if task == "reverse" else src.clone()
    col = lambda tok: torch.full((batch, 1), tok, dtype=torch.long)
    return src, torch.cat([col(BOS), y], 1), torch.cat([y, col(EOS)], 1)
