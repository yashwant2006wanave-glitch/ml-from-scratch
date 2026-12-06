# ML Algorithms from Scratch

Classical machine learning algorithms implemented from scratch using **NumPy**, and deep-learning models implemented using **PyTorch**, including hand-written layers, attention mechanisms, loss functions, and optimizers.

Every component is validated numerically against scikit-learn, `torch.nn`, and `torch.optim`.

## What Is Implemented

### NumPy (`mlscratch/numpy_ml/`)

| Module | Contents |
|---|---|
| `optimizers.py` | SGD (momentum, Nesterov, weight decay), Adam, damped Newton's method with Armijo line search |
| `linear_models.py` | Ridge, Lasso, Binary Logistic Regression |
| `decision_tree.py` | CART classifier (Gini/entropy) and regressor |
| `svm.py` | Kernel SVM (linear, polynomial, RBF) using SMO and QP solvers |
| `multiclass.py` | One-vs-rest wrapper |

### PyTorch (`mlscratch/torch_dl/`)

| Module | Contents |
|---|---|
| `losses.py` | Log-softmax, cross-entropy, MSE, stable BCE-with-logits |
| `optimizers.py` | SGD, Adam, AdamW as `torch.optim.Optimizer` subclasses |
| `models.py` | Linear, Conv2d, feed-forward network, CNN, RNN, LSTM, sequence classifier |
| `transformer.py` | Scaled dot-product attention, multi-head attention, LayerNorm, positional encoding, encoder/decoder layers, full encoder-decoder Transformer |

## Run It

```bash
pip install -r requirements.txt

python -m pytest tests -q
python scripts/evaluate_numpy.py
python scripts/evaluate_torch.py
```

The evaluation scripts generate results in the `results/` directory.

Everything runs offline on CPU. Datasets are bundled with scikit-learn, while deep-learning experiments use the 8x8 digits dataset, tabular datasets, and synthetic copy/reverse sequences.

## Validation

### NumPy vs scikit-learn

- Ridge, Lasso, and Logistic Regression coefficients match scikit-learn to approximately 1e-8 or better.
- SMO and QP SVM solvers achieve matching dual objectives and predictions on evaluated datasets.
- Decision trees match impurity, best-split gain, and stopping decisions at every evaluated node.
- On tie-free data, tree structures and predictions are identical.

### PyTorch vs torch.nn / torch.optim

- Linear, Conv2d, RNN, LSTM, LayerNorm, cross-entropy, and attention implementations are validated in forward and backward passes.
- SGD, Adam, and AdamW follow the `torch.optim` trajectory to approximately 1e-10 over 25 steps.
- Transformer tests validate causal masking, source padding, and gradient flow.
- The test suite was mutation-checked to verify that deliberately introduced implementation errors are detected.

### Headline Results

- Digits FFN: 97.6%
- CNN: 96.4%
- LSTM: 96.7%
- RNN: 94.4%
- Transformer sequence reversal: 99.8% exact match
- Transformer copying: 95.9%

## Known Limitations

- **Decision-tree ties:** Equal-gain splits may differ from scikit-learn because tie-breaking behaviour differs.
- **Transformer training trajectories:** Small numerical differences can grow during Adam training, leading to different final accuracies.
- **Binary classifiers:** SVM and Logistic Regression are binary; multiclass classification uses One-vs-Rest.
- **SMO performance:** The pure Python implementation is intended for hundreds to a few thousand samples.
- **Not implemented:** Kernel caching, multi-layer/bidirectional RNNs, beam search, and learning-rate schedules.

## Project Structure

```text
mlscratch/
├── numpy_ml/
│   ├── optimizers.py
│   ├── linear_models.py
│   ├── decision_tree.py
│   ├── svm.py
│   └── multiclass.py
│
└── torch_dl/
    ├── losses.py
    ├── optimizers.py
    ├── models.py
    └── transformer.py

tests/
scripts/
results/
requirements.txt
README.md
```

## Objective

The goal of this project is to understand the mathematical foundations and internal workings of machine learning and deep-learning algorithms by implementing and validating them from scratch.