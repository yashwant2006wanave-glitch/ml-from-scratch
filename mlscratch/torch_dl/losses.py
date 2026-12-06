"""Loss functions written from scratch with basic tensor ops (no torch.nn.functional losses)."""
from __future__ import annotations

import torch


def log_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically stable log-softmax via the max-shift trick."""
    shifted = x - x.max(dim=dim, keepdim=True).values
    return shifted - torch.log(torch.exp(shifted).sum(dim=dim, keepdim=True))


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    e = torch.exp(x - x.max(dim=dim, keepdim=True).values)
    return e / e.sum(dim=dim, keepdim=True)


def _reduce(loss: torch.Tensor, reduction: str) -> torch.Tensor:
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"unknown reduction {reduction!r}")


def cross_entropy(logits: torch.Tensor, target: torch.Tensor, ignore_index: int = -100,
                  label_smoothing: float = 0.0, reduction: str = "mean") -> torch.Tensor:
    """Cross-entropy with optional label smoothing and ignored targets.

    ``logits``: (N, C, ...) with the class dimension at index 1 (same convention as PyTorch);
    ``target``: (N, ...) integer class ids. With ``reduction='mean'`` the sum is divided by the
    number of non-ignored targets. Label smoothing mixes the one-hot target with a uniform
    distribution over all C classes: (1 - eps) * NLL + eps * mean_c(-log p_c).
    """
    logp = log_softmax(logits, dim=1)
    valid = target != ignore_index
    safe_target = torch.where(valid, target, torch.zeros_like(target))
    nll = -logp.gather(1, safe_target.unsqueeze(1)).squeeze(1)
    loss = nll
    if label_smoothing > 0.0:
        smooth = -logp.mean(dim=1)
        loss = (1.0 - label_smoothing) * nll + label_smoothing * smooth
    loss = loss * valid
    if reduction == "mean":
        return loss.sum() / valid.sum().clamp(min=1)
    return _reduce(loss, reduction)


def mse_loss(pred: torch.Tensor, target: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    return _reduce((pred - target) ** 2, reduction)


def bce_with_logits(logits: torch.Tensor, target: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """Stable binary cross-entropy: max(x, 0) - x*y + log(1 + exp(-|x|))."""
    loss = logits.clamp(min=0) - logits * target + torch.log1p(torch.exp(-logits.abs()))
    return _reduce(loss, reduction)
