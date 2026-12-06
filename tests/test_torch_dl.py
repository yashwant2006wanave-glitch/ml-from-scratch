"""Numerical-correctness tests for the PyTorch components, checked against torch.nn / torch.optim.

Everything is compared in float64 so agreement is tight (~1e-10), not merely "close in float32".
"""
import copy
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mlscratch.torch_dl import losses, models, optimizers, transformer

ATOL = 1e-9


@pytest.fixture(autouse=True)
def _float64_and_seed():
    """float64 for tight comparisons; restored afterwards so other test modules are unaffected."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    yield
    torch.set_default_dtype(previous)


# ---------------------------------------------------------------------------- losses
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_cross_entropy_matches_torch(reduction, smoothing):
    logits = torch.randn(12, 7, requires_grad=True)
    target = torch.randint(0, 7, (12,))
    target[3] = target[8] = -100  # ignored positions
    ref_logits = logits.detach().clone().requires_grad_()
    ours = losses.cross_entropy(logits, target, label_smoothing=smoothing, reduction=reduction)
    ref = F.cross_entropy(ref_logits, target, label_smoothing=smoothing, reduction=reduction)
    assert torch.allclose(ours, ref, atol=ATOL)
    g = torch.randn_like(ours)
    ours.backward(g)
    ref.backward(g)
    assert torch.allclose(logits.grad, ref_logits.grad, atol=ATOL)


def test_cross_entropy_sequence_shape_with_padding_ignored():
    logits = torch.randn(4, 9, 5, requires_grad=True)  # (N, C, T)
    target = torch.randint(0, 9, (4, 5))
    target[:, -2:] = 0
    ours = losses.cross_entropy(logits, target, ignore_index=0, label_smoothing=0.05)
    ref = F.cross_entropy(logits, target, ignore_index=0, label_smoothing=0.05)
    assert torch.allclose(ours, ref, atol=ATOL)


def test_log_softmax_is_stable_for_huge_logits():
    x = torch.tensor([[1000.0, 0.0, -1000.0]])
    assert torch.isfinite(losses.log_softmax(x)).all()
    assert torch.allclose(losses.log_softmax(x), F.log_softmax(x, dim=-1))


def test_mse_and_bce_match_torch():
    a, b = torch.randn(20), torch.randn(20)
    assert torch.allclose(losses.mse_loss(a, b), F.mse_loss(a, b))
    t = (torch.rand(20) > 0.5).double()
    assert torch.allclose(losses.bce_with_logits(a * 30, t), F.binary_cross_entropy_with_logits(a * 30, t))


# ------------------------------------------------------------------------- optimizers
OPT_CASES = [
    ("sgd", dict(lr=0.1), torch.optim.SGD),
    ("sgd", dict(lr=0.05, momentum=0.9), torch.optim.SGD),
    ("sgd", dict(lr=0.05, momentum=0.9, nesterov=True, weight_decay=1e-2), torch.optim.SGD),
    ("sgd", dict(lr=0.05, momentum=0.8, dampening=0.3), torch.optim.SGD),
    ("adam", dict(lr=0.01), torch.optim.Adam),
    ("adam", dict(lr=0.01, weight_decay=0.05), torch.optim.Adam),
    ("adamw", dict(lr=0.01, weight_decay=0.1), torch.optim.AdamW),
]


@pytest.mark.parametrize("name,kwargs,ref_cls", OPT_CASES)
def test_optimizers_follow_torch_optim_trajectory(name, kwargs, ref_cls):
    ours_cls = {"sgd": optimizers.SGD, "adam": optimizers.Adam, "adamw": optimizers.AdamW}[name]
    net_a = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 1))
    net_b = copy.deepcopy(net_a)
    opt_a, opt_b = ours_cls(net_a.parameters(), **kwargs), ref_cls(net_b.parameters(), **kwargs)
    X, y = torch.randn(32, 5), torch.randn(32, 1)
    for _ in range(25):
        for net, opt in ((net_a, opt_a), (net_b, opt_b)):
            opt.zero_grad()
            F.mse_loss(net(X), y).backward()
            opt.step()
    for pa, pb in zip(net_a.parameters(), net_b.parameters()):
        assert torch.allclose(pa, pb, atol=1e-10), f"{name} {kwargs} diverged from torch.optim"


# ------------------------------------------------------------------------------ layers
def test_linear_matches_torch_forward_and_backward():
    ours, ref = models.Linear(6, 4), nn.Linear(6, 4)
    with torch.no_grad():
        ref.weight.copy_(ours.weight), ref.bias.copy_(ours.bias)
    x = torch.randn(3, 6, requires_grad=True)
    x2 = x.detach().clone().requires_grad_()
    ours(x).pow(2).sum().backward()
    ref(x2).pow(2).sum().backward()
    assert torch.allclose(x.grad, x2.grad, atol=ATOL)
    assert torch.allclose(ours.weight.grad, ref.weight.grad, atol=ATOL)


@pytest.mark.parametrize("k,stride,padding", [(3, 1, 0), (3, 1, 1), (3, 2, 1), (5, 1, 2), (1, 1, 0)])
def test_conv2d_matches_torch(k, stride, padding):
    ours, ref = models.Conv2d(3, 5, k, stride, padding), nn.Conv2d(3, 5, k, stride, padding)
    with torch.no_grad():
        ref.weight.copy_(ours.weight), ref.bias.copy_(ours.bias)
    x = torch.randn(2, 3, 9, 9, requires_grad=True)
    x2 = x.detach().clone().requires_grad_()
    out_a, out_b = ours(x), ref(x2)
    assert out_a.shape == out_b.shape and torch.allclose(out_a, out_b, atol=ATOL)
    out_a.pow(2).sum().backward()
    out_b.pow(2).sum().backward()
    assert torch.allclose(x.grad, x2.grad, atol=ATOL)
    assert torch.allclose(ours.weight.grad, ref.weight.grad, atol=ATOL)


@pytest.mark.parametrize("nonlinearity", ["tanh", "relu"])
def test_rnn_matches_torch(nonlinearity):
    ours = models.RNN(4, 6, nonlinearity)
    ref = nn.RNN(4, 6, nonlinearity=nonlinearity, batch_first=True)
    with torch.no_grad():
        for n in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            getattr(ref, n + "_l0").copy_(getattr(ours, n))
    x = torch.randn(3, 7, 4, requires_grad=True)
    x2 = x.detach().clone().requires_grad_()
    out_a, h_a = ours(x)
    out_b, h_b = ref(x2)
    assert torch.allclose(out_a, out_b, atol=ATOL) and torch.allclose(h_a, h_b[0], atol=ATOL)
    out_a.sum().backward()
    out_b.sum().backward()
    assert torch.allclose(x.grad, x2.grad, atol=ATOL)
    assert torch.allclose(ours.weight_hh.grad, ref.weight_hh_l0.grad, atol=ATOL)


def test_lstm_matches_torch():
    ours, ref = models.LSTM(4, 6), nn.LSTM(4, 6, batch_first=True)
    with torch.no_grad():
        for n in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            getattr(ref, n + "_l0").copy_(getattr(ours, n))
    x = torch.randn(3, 7, 4, requires_grad=True)
    x2 = x.detach().clone().requires_grad_()
    out_a, (h_a, c_a) = ours(x)
    out_b, (h_b, c_b) = ref(x2)
    assert torch.allclose(out_a, out_b, atol=ATOL)
    assert torch.allclose(h_a, h_b[0], atol=ATOL) and torch.allclose(c_a, c_b[0], atol=ATOL)
    out_a.pow(2).sum().backward()
    out_b.pow(2).sum().backward()
    assert torch.allclose(x.grad, x2.grad, atol=ATOL)
    assert torch.allclose(ours.weight_ih.grad, ref.weight_ih_l0.grad, atol=ATOL)


def test_model_output_shapes():
    assert models.FeedForwardNet(64, [32, 16], 10)(torch.randn(5, 64)).shape == (5, 10)
    assert models.FeedForwardNet(64, [32], 10)(torch.randn(5, 1, 8, 8)).shape == (5, 10)  # flattens
    assert models.SimpleCNN(1, 10, (8, 16), 8)(torch.randn(5, 1, 8, 8)).shape == (5, 10)
    assert models.SequenceClassifier(8, 16, 10, "lstm")(torch.randn(5, 8, 8)).shape == (5, 10)
    assert models.SequenceClassifier(8, 16, 10, "rnn")(torch.randn(5, 8, 8)).shape == (5, 10)


# ----------------------------------------------------------------------- transformer
def test_scaled_dot_product_attention_matches_torch():
    q, k, v = torch.randn(2, 3, 5, 8), torch.randn(2, 3, 7, 8), torch.randn(2, 3, 7, 8)
    mask = torch.rand(2, 1, 5, 7) > 0.3
    mask[..., 0] = True  # no fully masked rows
    out, attn = transformer.scaled_dot_product_attention(q, k, v, mask)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.allclose(out, ref, atol=ATOL)
    assert torch.allclose(attn.sum(-1), torch.ones(2, 3, 5))
    assert (attn[~mask.expand_as(attn)] < 1e-12).all()  # masked keys get ~zero weight


def test_multihead_attention_matches_torch_with_causal_and_padding_masks():
    d, h, b, t = 16, 4, 3, 6
    ours = transformer.MultiHeadAttention(d, h)
    ref = nn.MultiheadAttention(d, h, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([ours.w_q.weight, ours.w_k.weight, ours.w_v.weight]))
        ref.in_proj_bias.copy_(torch.cat([ours.w_q.bias, ours.w_k.bias, ours.w_v.bias]))
        ref.out_proj.weight.copy_(ours.w_o.weight), ref.out_proj.bias.copy_(ours.w_o.bias)
    x = torch.randn(b, t, d)
    lengths = torch.tensor([6, 4, 2])
    keep = torch.arange(t)[None] < lengths[:, None]                  # right-padded, True = real token
    mask = keep[:, None, None, :] & transformer.causal_mask(t)       # (B,1,T,T), True = may attend
    out = ours(x, x, x, mask)
    # torch.nn.MultiheadAttention uses the opposite convention (True = masked out)
    ref_out, ref_w = ref(x, x, x, attn_mask=~transformer.causal_mask(t)[0, 0], key_padding_mask=~keep,
                         need_weights=True, average_attn_weights=False)
    assert torch.allclose(out, ref_out, atol=ATOL)
    assert torch.allclose(ours.attn_weights, ref_w, atol=ATOL)


def test_mask_accepts_3d_batch_masks():
    mha = transformer.MultiHeadAttention(8, 2)
    x = torch.randn(2, 5, 8)
    m3 = torch.tril(torch.ones(5, 5, dtype=torch.bool)).expand(2, 5, 5)
    assert torch.allclose(mha(x, x, x, m3), mha(x, x, x, m3.unsqueeze(1)))


def test_layernorm_matches_torch():
    ours, ref = transformer.LayerNorm(12), nn.LayerNorm(12)
    with torch.no_grad():
        ours.gamma.copy_(torch.randn(12)), ours.beta.copy_(torch.randn(12))
        ref.weight.copy_(ours.gamma), ref.bias.copy_(ours.beta)
    x = torch.randn(4, 5, 12) * 3 + 2
    assert torch.allclose(ours(x), ref(x), atol=ATOL)


def test_positional_encoding_formula():
    d = 8
    pe = transformer.PositionalEncoding(d, max_len=20).pe
    assert pe.shape == (20, d)
    for pos in (0, 3, 17):
        for i in range(d // 2):
            angle = pos / (10000 ** (2 * i / d))
            assert math.isclose(pe[pos, 2 * i].item(), math.sin(angle), abs_tol=1e-6)
            assert math.isclose(pe[pos, 2 * i + 1].item(), math.cos(angle), abs_tol=1e-6)


def _tiny_transformer(**kw):
    return transformer.Transformer(src_vocab=20, tgt_vocab=20, d_model=16, n_heads=4, n_layers=2,
                                   d_ff=32, dropout=0.0, **kw).eval()


def test_decoder_is_causal():
    model = _tiny_transformer()
    src = torch.randint(3, 20, (2, 6))
    tgt = torch.randint(3, 20, (2, 7))
    base = model(src, tgt)
    changed = tgt.clone()
    changed[:, 4:] = torch.randint(3, 20, (2, 3))  # alter only "future" tokens
    out = model(src, changed)
    assert torch.allclose(base[:, :4], out[:, :4], atol=1e-10)   # positions 0..3 unaffected
    assert not torch.allclose(base[:, 4:], out[:, 4:])


def test_source_padding_is_ignored():
    model = _tiny_transformer()
    src = torch.randint(3, 20, (2, 5))
    padded = torch.cat([src, torch.zeros(2, 4, dtype=torch.long)], dim=1)  # PAD = 0
    tgt = torch.randint(3, 20, (2, 4))
    assert torch.allclose(model(src, tgt), model(padded, tgt), atol=1e-9)


def test_transformer_gradients_flow_to_every_parameter():
    model = transformer.Transformer(20, 20, d_model=16, n_heads=4, n_layers=2, d_ff=32, dropout=0.0)
    src, tgt = torch.randint(3, 20, (4, 6)), torch.randint(3, 20, (4, 5))
    losses.cross_entropy(model(src, tgt).transpose(1, 2), tgt).backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not missing, f"no gradient for: {missing}"


def test_greedy_decode_shapes_and_special_tokens():
    model = _tiny_transformer()
    out = model.greedy_decode(torch.randint(3, 20, (3, 5)), bos_idx=1, eos_idx=2, max_len=8)
    assert out.shape[0] == 3 and out.shape[1] <= 8 and (out[:, 0] == 1).all()
