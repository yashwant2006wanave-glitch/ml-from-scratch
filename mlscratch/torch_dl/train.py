"""Training / evaluation loops used by the scripts and tests (custom loss + custom optimizers)."""
from __future__ import annotations

import torch

from .data import BOS, EOS, PAD, make_seq_batch
from .losses import cross_entropy


def train_classifier(model, optimizer, Xtr, ytr, Xte, yte, epochs: int = 30, batch_size: int = 64,
                     loss_fn=cross_entropy, seed: int = 0):
    """Mini-batch training loop. Returns {'train_loss': [...], 'test_acc': [...]} per epoch."""
    gen = torch.Generator().manual_seed(seed)
    n, history = Xtr.shape[0], {"train_loss": [], "test_acc": []}
    for _ in range(epochs):
        model.train()
        perm, total = torch.randperm(n, generator=gen), 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * idx.numel()
        history["train_loss"].append(total / n)
        history["test_acc"].append(accuracy(model, Xte, yte))
    return history


@torch.no_grad()
def accuracy(model, X, y) -> float:
    model.eval()
    return (model(X).argmax(-1) == y).float().mean().item()


def train_seq2seq(model, optimizer, steps: int = 600, batch_size: int = 64, length: int = 6,
                  n_symbols: int = 8, task: str = "reverse", seed: int = 0, loss_fn=cross_entropy):
    """Train an encoder-decoder on a synthetic copy/reverse task; returns the loss history."""
    gen = torch.Generator().manual_seed(seed)
    losses = []
    model.train()
    for _ in range(steps):
        src, tgt_in, tgt_out = make_seq_batch(batch_size, length, n_symbols, task, gen)
        optimizer.zero_grad()
        logits = model(src, tgt_in)                                   # (B, T, V)
        loss = loss_fn(logits.transpose(1, 2), tgt_out, ignore_index=PAD)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def seq2seq_exact_match(model, n: int = 512, length: int = 6, n_symbols: int = 8,
                        task: str = "reverse", seed: int = 123):
    """Greedy-decode fresh sequences; returns (sequence exact-match, per-token accuracy)."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    src, _, tgt_out = make_seq_batch(n, length, n_symbols, task, gen)
    pred = model.greedy_decode(src, BOS, EOS, max_len=length + 2)[:, 1:length + 1]
    target = tgt_out[:, :length]
    return (pred == target).all(1).float().mean().item(), (pred == target).float().mean().item()
