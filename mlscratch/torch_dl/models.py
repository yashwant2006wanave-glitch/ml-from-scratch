"""Feed-forward, convolutional and recurrent networks built from custom layers.

``Linear``, ``Conv2d`` (im2col + matmul), ``RNN`` and ``LSTM`` (explicit time loops) are written by
hand and are numerically checked against their ``torch.nn`` counterparts in the test-suite.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Linear(nn.Module):
    """y = x W^T + b, with PyTorch's default initialisation."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if bias:
            bound = 1 / math.sqrt(in_features)
            self.bias = nn.Parameter(torch.empty(out_features).uniform_(-bound, bound))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        out = x @ self.weight.t()
        return out if self.bias is None else out + self.bias


class Conv2d(nn.Module):
    """2-D convolution implemented as im2col (``unfold``) followed by a matrix multiplication."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1,
                 padding: int = 0, bias: bool = True):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if bias:
            bound = 1 / math.sqrt(in_channels * kernel_size ** 2)
            self.bias = nn.Parameter(torch.empty(out_channels).uniform_(-bound, bound))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        n, _, h, w = x.shape
        k, s, p = self.kernel_size, self.stride, self.padding
        cols = F.unfold(x, k, padding=p, stride=s)                  # (N, C*k*k, L)
        out = self.weight.view(self.out_channels, -1) @ cols        # (N, O, L)
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1)
        h_out, w_out = (h + 2 * p - k) // s + 1, (w + 2 * p - k) // s + 1
        return out.view(n, self.out_channels, h_out, w_out)


_ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}


class FeedForwardNet(nn.Module):
    """Multi-layer perceptron; inputs with more than 2 dims are flattened."""

    def __init__(self, in_dim: int, hidden_dims, out_dim: int, activation: str = "relu",
                 dropout: float = 0.0):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden_dims:
            layers += [Linear(d, h), _ACTIVATIONS[activation]()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(1) if x.dim() > 2 else x)


class SimpleCNN(nn.Module):
    """[Conv3x3 -> ReLU -> MaxPool2] x len(channels) -> Linear classifier."""

    def __init__(self, in_channels: int = 1, num_classes: int = 10, channels=(16, 32),
                 image_size: int = 8, dropout: float = 0.0):
        super().__init__()
        blocks, c = [], in_channels
        for out_c in channels:
            blocks += [Conv2d(c, out_c, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
            c, image_size = out_c, image_size // 2
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(nn.Dropout(dropout), Linear(c * image_size ** 2, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


class RNN(nn.Module):
    """Single-layer Elman RNN, batch-first. Parameter layout matches ``torch.nn.RNN``."""

    def __init__(self, input_size: int, hidden_size: int, nonlinearity: str = "tanh"):
        super().__init__()
        self.input_size, self.hidden_size = input_size, hidden_size
        self.act = {"tanh": torch.tanh, "relu": torch.relu}[nonlinearity]
        bound = 1 / math.sqrt(hidden_size)
        self.weight_ih = nn.Parameter(torch.empty(hidden_size, input_size).uniform_(-bound, bound))
        self.weight_hh = nn.Parameter(torch.empty(hidden_size, hidden_size).uniform_(-bound, bound))
        self.bias_ih = nn.Parameter(torch.empty(hidden_size).uniform_(-bound, bound))
        self.bias_hh = nn.Parameter(torch.empty(hidden_size).uniform_(-bound, bound))

    def forward(self, x, h0=None):
        b, t, _ = x.shape
        h = x.new_zeros(b, self.hidden_size) if h0 is None else h0
        outputs = []
        for step in range(t):
            h = self.act(x[:, step] @ self.weight_ih.t() + self.bias_ih
                         + h @ self.weight_hh.t() + self.bias_hh)
            outputs.append(h)
        return torch.stack(outputs, dim=1), h


class LSTM(nn.Module):
    """Single-layer LSTM, batch-first; gate order (i, f, g, o) and layout match ``torch.nn.LSTM``."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size, self.hidden_size = input_size, hidden_size
        bound = 1 / math.sqrt(hidden_size)
        self.weight_ih = nn.Parameter(torch.empty(4 * hidden_size, input_size).uniform_(-bound, bound))
        self.weight_hh = nn.Parameter(torch.empty(4 * hidden_size, hidden_size).uniform_(-bound, bound))
        self.bias_ih = nn.Parameter(torch.empty(4 * hidden_size).uniform_(-bound, bound))
        self.bias_hh = nn.Parameter(torch.empty(4 * hidden_size).uniform_(-bound, bound))

    def forward(self, x, state=None):
        b, t, _ = x.shape
        if state is None:
            h, c = x.new_zeros(b, self.hidden_size), x.new_zeros(b, self.hidden_size)
        else:
            h, c = state
        outputs = []
        for step in range(t):
            gates = (x[:, step] @ self.weight_ih.t() + self.bias_ih
                     + h @ self.weight_hh.t() + self.bias_hh)
            i, f, g, o = gates.chunk(4, dim=-1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
            outputs.append(h)
        return torch.stack(outputs, dim=1), (h, c)


class SequenceClassifier(nn.Module):
    """Runs an RNN/LSTM over a sequence and classifies from the final hidden state."""

    def __init__(self, input_size: int, hidden_size: int, num_classes: int, cell: str = "lstm"):
        super().__init__()
        self.rnn = LSTM(input_size, hidden_size) if cell == "lstm" else RNN(input_size, hidden_size)
        self.head = Linear(hidden_size, num_classes)

    def forward(self, x):
        _, last = self.rnn(x)
        h = last[0] if isinstance(last, tuple) else last
        return self.head(h)
