"""Train every PyTorch model twice from identical weights and data order:

  custom : our Adam + our cross-entropy (+ our layers)
  torch  : torch.optim.Adam + F.cross_entropy (same layers, same init)

and compare accuracy, loss and the final parameter difference.

Usage:  python scripts/evaluate_torch.py   ->  results/torch_results.{md,json}, results/torch_curves.png
"""
import copy
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from sklearn import datasets as skd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from mlscratch.torch_dl import models, optimizers, transformer
from mlscratch.torch_dl.data import PAD, load_digits_tensors
from mlscratch.torch_dl.losses import cross_entropy
from mlscratch.torch_dl.train import seq2seq_exact_match, train_classifier, train_seq2seq

ROWS, CURVES = [], {}


def max_param_diff(a, b):
    return max((pa - pb).abs().max().item() for pa, pb in zip(a.parameters(), b.parameters()))


def compare_classifier(dataset, name, make_model, data, lr, epochs, reshape=lambda x: x):
    Xtr, Xte, ytr, yte = data
    Xtr, Xte = reshape(Xtr), reshape(Xte)
    torch.manual_seed(0)
    custom = make_model()
    ref = copy.deepcopy(custom)
    t = time.perf_counter()
    h_c = train_classifier(custom, optimizers.Adam(custom.parameters(), lr=lr), Xtr, ytr, Xte, yte,
                           epochs=epochs, loss_fn=cross_entropy)
    secs = time.perf_counter() - t
    h_r = train_classifier(ref, torch.optim.Adam(ref.parameters(), lr=lr), Xtr, ytr, Xte, yte,
                           epochs=epochs, loss_fn=F.cross_entropy)
    ROWS.append(dict(dataset=dataset, model=name, metric="test accuracy", custom=h_c["test_acc"][-1],
                     torch_ref=h_r["test_acc"][-1], abs_diff=abs(h_c["test_acc"][-1] - h_r["test_acc"][-1]),
                     final_train_loss_custom=h_c["train_loss"][-1], final_train_loss_torch=h_r["train_loss"][-1],
                     max_param_diff=max_param_diff(custom, ref), seconds=round(secs, 1)))
    CURVES[f"{dataset}: {name}"] = h_c["test_acc"]
    print(f"  {dataset:14s} {name:22s} custom {h_c['test_acc'][-1]:.4f} | torch {h_r['test_acc'][-1]:.4f}", flush=True)


def tabular(loader):
    X, y = loader(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    sc = StandardScaler().fit(Xtr)
    f, l = (lambda a: torch.tensor(a, dtype=torch.float32)), (lambda a: torch.tensor(a, dtype=torch.long))
    return f(sc.transform(Xtr)), f(sc.transform(Xte)), l(ytr), l(yte)


def compare_transformer(task, steps=600):
    mk = lambda: transformer.Transformer(11, 11, d_model=64, n_heads=4, n_layers=2, d_ff=128,
                                         dropout=0.0, pad_idx=PAD)
    torch.manual_seed(0)
    custom = mk()
    ref = copy.deepcopy(custom)
    t = time.perf_counter()
    l_c = train_seq2seq(custom, optimizers.Adam(custom.parameters(), lr=2e-3, betas=(0.9, 0.98)),
                        steps=steps, task=task, loss_fn=cross_entropy)
    secs = time.perf_counter() - t
    l_r = train_seq2seq(ref, torch.optim.Adam(ref.parameters(), lr=2e-3, betas=(0.9, 0.98)),
                        steps=steps, task=task, loss_fn=F.cross_entropy)
    (em_c, tok_c), (em_r, tok_r) = seq2seq_exact_match(custom, task=task), seq2seq_exact_match(ref, task=task)
    for metric, a, b in [("sequence exact-match", em_c, em_r), ("token accuracy", tok_c, tok_r)]:
        ROWS.append(dict(dataset=f"synthetic {task} (len 6, 8 symbols)", model="Encoder-Decoder Transformer",
                         metric=metric, custom=a, torch_ref=b, abs_diff=abs(a - b),
                         final_train_loss_custom=l_c[-1], final_train_loss_torch=l_r[-1],
                         max_param_diff=max_param_diff(custom, ref), seconds=round(secs, 1)))
    CURVES[f"transformer {task}: loss (custom)"] = l_c
    CURVES[f"transformer {task}: loss (torch)"] = l_r
    print(f"  transformer {task:8s} exact-match custom {em_c:.3f} | torch {em_r:.3f}", flush=True)


MARKS = (1, 5, 20, 50, 100, 200, 400, 600)


def lockstep_divergence(dtype, steps=600):
    """Train custom vs torch.optim Transformers in lockstep on identical batches; record max|dparam|.

    A correct implementation starts at machine precision. Adam-trained Transformers then amplify
    rounding noise exponentially, so the gap grows smoothly (a bug would be visible at step 1).
    """
    from mlscratch.torch_dl.data import make_seq_batch

    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        torch.manual_seed(0)
        a = transformer.Transformer(11, 11, d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.0, pad_idx=PAD)
        b = copy.deepcopy(a)
        opt_a = optimizers.Adam(a.parameters(), lr=2e-3, betas=(0.9, 0.98))
        opt_b = torch.optim.Adam(b.parameters(), lr=2e-3, betas=(0.9, 0.98))
        gen, out = torch.Generator().manual_seed(0), {}
        for s in range(1, steps + 1):
            src, tin, tout = make_seq_batch(64, 6, 8, "reverse", gen)
            for m, o, lf in ((a, opt_a, cross_entropy), (b, opt_b, F.cross_entropy)):
                o.zero_grad()
                lf(m(src, tin).transpose(1, 2), tout, ignore_index=PAD).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                o.step()
            if s in MARKS:
                out[s] = max_param_diff(a, b)
        return out
    finally:
        torch.set_default_dtype(previous)


def divergence_markdown(div):
    head = "| Precision | " + " | ".join(f"step {s}" for s in MARKS) + " |"
    sep = "|---|" + "---:|" * len(MARKS)
    rows = [f"| {k} | " + " | ".join(f"{v[s]:.1e}" for s in MARKS) + " |" for k, v in div.items()]
    return "\n".join([head, sep] + rows)


def to_markdown(rows):
    out = ["| Dataset | Model | Metric | Custom stack | torch.optim + F.cross_entropy | \\|diff\\| | Final train loss (custom / torch) | max \\|dparam\\| |",
           "|---|---|---|---:|---:|---:|---|---:|"]
    for r in rows:
        out.append(f"| {r['dataset']} | {r['model']} | {r['metric']} | {r['custom']:.4f} | {r['torch_ref']:.4f} | "
                   f"{r['abs_diff']:.4f} | {r['final_train_loss_custom']:.4f} / {r['final_train_loss_torch']:.4f} | "
                   f"{r['max_param_diff']:.1e} |")
    return "\n".join(out)


def plot(path, div):
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 4))
    for k, v in div.items():
        a3.plot(list(v), list(v.values()), marker="o", label=k)
    a3.set(title="Transformer: max |param diff|, custom vs torch.optim", xlabel="training step",
           ylabel="max |dparam|", yscale="log")
    a3.legend(), a3.grid(alpha=0.3)
    for k, v in CURVES.items():
        if k.startswith("digits"):
            a1.plot(range(1, len(v) + 1), v, label=k.split(": ")[1])
    a1.set(title="digits: test accuracy per epoch (custom stack)", xlabel="epoch", ylabel="accuracy", ylim=(0.5, 1.0))
    a1.legend(), a1.grid(alpha=0.3)
    for task, ls in (("reverse", "-"), ("copy", "--")):
        a2.plot(CURVES[f"transformer {task}: loss (custom)"], ls, label=f"{task} (custom)")
        a2.plot(CURVES[f"transformer {task}: loss (torch)"], ":", label=f"{task} (torch.optim)")
    a2.set(title="Transformer training loss", xlabel="step", ylabel="cross-entropy", yscale="log")
    a2.legend(), a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    print("classification", flush=True)
    digits = load_digits_tensors()
    Xtr = digits[0]
    compare_classifier("digits", "Feedforward net", lambda: models.FeedForwardNet(64, [64, 32], 10), digits, 3e-3, 25)
    compare_classifier("digits", "CNN (custom im2col conv)", lambda: models.SimpleCNN(1, 10, (8, 16), 8), digits, 3e-3, 15,
                       reshape=lambda x: x.view(-1, 1, 8, 8))
    compare_classifier("digits", "LSTM (rows as steps)", lambda: models.SequenceClassifier(8, 32, 10, "lstm"), digits, 5e-3, 25,
                       reshape=lambda x: x.view(-1, 8, 8))
    compare_classifier("digits", "RNN (rows as steps)", lambda: models.SequenceClassifier(8, 32, 10, "rnn"), digits, 3e-3, 30,
                       reshape=lambda x: x.view(-1, 8, 8))
    for name, loader, d_in, n_cls in [("iris", skd.load_iris, 4, 3), ("wine", skd.load_wine, 13, 3),
                                      ("breast_cancer", skd.load_breast_cancer, 30, 2)]:
        compare_classifier(name, "Feedforward net", lambda d=d_in, c=n_cls: models.FeedForwardNet(d, [32, 16], c),
                           tabular(loader), 3e-3, 60)
    print("transformer", flush=True)
    for task in ("reverse", "copy"):
        compare_transformer(task)

    print("transformer lockstep divergence", flush=True)
    DIV = {"float32": lockstep_divergence(torch.float32), "float64": lockstep_divergence(torch.float64)}

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "torch_results.json"), "w") as f:
        json.dump(dict(rows=ROWS, transformer_divergence=DIV), f, indent=2)
    md = to_markdown(ROWS)
    div_md = divergence_markdown(DIV)
    with open(os.path.join(ROOT, "results", "torch_results.md"), "w") as f:
        f.write(md + "\n\n### Transformer trajectory equivalence (max |param diff|, custom vs torch.optim)\n\n"
                + div_md + "\n")
    plot(os.path.join(ROOT, "results", "torch_curves.png"), DIV)
    print("\n" + md + "\n\n" + div_md)
