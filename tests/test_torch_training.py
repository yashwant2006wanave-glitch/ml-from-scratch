"""End-to-end training tests: custom layers + custom loss + custom optimizers learn real tasks.

Thresholds sit well below measured results (FFN ~97.6%, CNN ~96.4%, LSTM ~96.7%, RNN ~94.4%,
Transformer reversal ~99.8% exact match) so they are robust to tiny numeric differences.
"""
import pytest
import torch

from mlscratch.torch_dl import models, optimizers, transformer
from mlscratch.torch_dl.data import PAD, load_digits_tensors
from mlscratch.torch_dl.train import seq2seq_exact_match, train_classifier, train_seq2seq


@pytest.fixture(scope="module")
def digits():
    return load_digits_tensors()


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def test_default_dtype_is_float32():
    assert torch.get_default_dtype() == torch.float32  # guards against dtype leaking between modules


@pytest.mark.parametrize("make_opt", [
    lambda p: optimizers.Adam(p, lr=3e-3),
    lambda p: optimizers.SGD(p, lr=0.05, momentum=0.9),
    lambda p: optimizers.AdamW(p, lr=3e-3, weight_decay=1e-3),
])
def test_feedforward_learns_digits(digits, make_opt):
    Xtr, Xte, ytr, yte = digits
    model = models.FeedForwardNet(64, [64, 32], 10)
    hist = train_classifier(model, make_opt(model.parameters()), Xtr, ytr, Xte, yte, epochs=25)
    assert hist["test_acc"][-1] > 0.93
    assert hist["train_loss"][-1] < 0.5 * hist["train_loss"][0]


def test_cnn_learns_digits(digits):
    Xtr, Xte, ytr, yte = digits
    model = models.SimpleCNN(1, 10, (8, 16), 8)
    hist = train_classifier(model, optimizers.Adam(model.parameters(), lr=3e-3),
                            Xtr.view(-1, 1, 8, 8), ytr, Xte.view(-1, 1, 8, 8), yte, epochs=15)
    assert hist["test_acc"][-1] > 0.92


@pytest.mark.parametrize("cell,lr,epochs,floor", [("lstm", 5e-3, 25, 0.92), ("rnn", 3e-3, 30, 0.88)])
def test_recurrent_models_classify_digit_rows(digits, cell, lr, epochs, floor):
    """Each 8x8 digit is read as a length-8 sequence of 8-pixel rows."""
    Xtr, Xte, ytr, yte = digits
    model = models.SequenceClassifier(8, 32, 10, cell)
    hist = train_classifier(model, optimizers.Adam(model.parameters(), lr=lr),
                            Xtr.view(-1, 8, 8), ytr, Xte.view(-1, 8, 8), yte, epochs=epochs)
    assert hist["test_acc"][-1] > floor


def test_transformer_learns_sequence_reversal():
    model = transformer.Transformer(11, 11, d_model=64, n_heads=4, n_layers=2, d_ff=128,
                                    dropout=0.0, pad_idx=PAD)
    opt = optimizers.Adam(model.parameters(), lr=2e-3, betas=(0.9, 0.98))
    losses = train_seq2seq(model, opt, steps=600, task="reverse")
    exact, token_acc = seq2seq_exact_match(model, task="reverse")
    assert losses[-1] < 0.1 * losses[0]
    assert exact > 0.9 and token_acc > 0.97
