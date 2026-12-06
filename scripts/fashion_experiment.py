
import pandas as pd
import numpy as np
import torch

from mlscratch.torch_dl import SimpleCNN
from mlscratch.numpy_ml.linear_models import LogisticRegression
from mlscratch.numpy_ml.multiclass import OneVsRest
from sklearn.linear_model import LogisticRegression as SKLogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.multiclass import OneVsRestClassifier as SKOneVsRest
from mlscratch.numpy_ml.decision_tree import DecisionTreeClassifier
from sklearn.tree import DecisionTreeClassifier as SKDecisionTree
from mlscratch.numpy_ml.svm import SVC
from sklearn.svm import SVC as SKSVC
from sklearn.model_selection import train_test_split

# Load datasets
train_df = pd.read_csv(
    "datasets/fashion-mnist/fashion-mnist_train.csv"
)

test_df = pd.read_csv(
    "datasets/fashion-mnist/fashion-mnist_test.csv"
)

# Separate images and labels
X_train = train_df.drop(columns=["label"]).values
y_train = train_df["label"].values

X_test = test_df.drop(columns=["label"]).values
y_test = test_df["label"].values

# Normalize pixel values (0-255 to 0-1)
X_train = X_train.astype(np.float32) / 255.0
X_test = X_test.astype(np.float32) / 255.0

# FFN input: (samples, 784)
X_train_ffn = torch.tensor(X_train, dtype=torch.float32)
X_test_ffn = torch.tensor(X_test, dtype=torch.float32)

# CNN input: (samples, 1, 28, 28)
X_train_cnn = X_train_ffn.reshape(-1, 1, 28, 28)
X_test_cnn = X_test_ffn.reshape(-1, 1, 28, 28)

# Labels
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

print("FFN Training Shape:", X_train_ffn.shape)
print("FFN Testing Shape:", X_test_ffn.shape)

print("\nCNN Training Shape:", X_train_cnn.shape)
print("CNN Testing Shape:", X_test_cnn.shape)

print("\nTraining Labels:", y_train.shape)
print("Testing Labels:", y_test.shape)

print("\nPixel Range:", X_train_ffn.min().item(),
      "to", X_train_ffn.max().item())


from mlscratch.torch_dl import FeedForwardNet, Adam
from mlscratch.torch_dl.train import train_classifier

# Reproducibility
torch.manual_seed(42)

# Create custom FFN
our_ffn = FeedForwardNet(
    in_dim=784,
    hidden_dims=[256, 128],
    out_dim=10,
    activation="relu",
    dropout=0.2
)

# Custom Adam optimizer
our_optimizer = Adam(
    our_ffn.parameters(),
    lr=0.001
)

# Train model
history = train_classifier(
    our_ffn,
    our_optimizer,
    X_train_ffn,
    y_train,
    X_test_ffn,
    y_test,
    epochs=15,
    batch_size=128,
    seed=42
)

# Final results
our_ffn_accuracy = history["test_acc"][-1]

print("\n========== CUSTOM FFN RESULTS ==========")
print("Final Training Loss:", history["train_loss"][-1])
print("Final Test Accuracy:", our_ffn_accuracy)
print("Accuracy Percentage:", round(our_ffn_accuracy * 100, 2), "%")


import torch.nn as nn
import torch.optim as optim

# Set seed
torch.manual_seed(42)

# Standard PyTorch FFN
reference_ffn = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Dropout(0.2),

    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Dropout(0.2),

    nn.Linear(128, 10)
)

# Optimizer and loss
reference_optimizer = optim.Adam(
    reference_ffn.parameters(),
    lr=0.001
)

criterion = nn.CrossEntropyLoss()

# Training
reference_history = []

for epoch in range(15):
    reference_ffn.train()

    permutation = torch.randperm(X_train_ffn.size(0))

    for i in range(0, X_train_ffn.size(0), 128):
        indices = permutation[i:i+128]

        batch_X = X_train_ffn[indices]
        batch_y = y_train[indices]

        reference_optimizer.zero_grad()

        outputs = reference_ffn(batch_X)
        loss = criterion(outputs, batch_y)

        loss.backward()
        reference_optimizer.step()

    # Evaluation
    reference_ffn.eval()

    with torch.no_grad():
        predictions = reference_ffn(X_test_ffn).argmax(dim=1)

        accuracy = (
            predictions == y_test
        ).float().mean().item()

    reference_history.append(accuracy)

# Results
reference_accuracy = reference_history[-1]

print("\n========== FFN COMPARISON ==========")
print("Custom FFN:", round(our_ffn_accuracy * 100, 2), "%")
print("PyTorch FFN:", round(reference_accuracy * 100, 2), "%")

print(
    "Absolute Difference:",
    round(abs(our_ffn_accuracy - reference_accuracy) * 100, 2),
    "percentage points"
)


# ==========================================
# CUSTOM CNN
# ==========================================

torch.manual_seed(42)

our_cnn = SimpleCNN(
    in_channels=1,
    num_classes=10,
    channels=(16, 32),
    image_size=28,
    dropout=0.2
)

our_cnn_optimizer = Adam(
    our_cnn.parameters(),
    lr=0.001
)

cnn_history = train_classifier(
    our_cnn,
    our_cnn_optimizer,
    X_train_cnn,
    y_train,
    X_test_cnn,
    y_test,
    epochs=15,
    batch_size=128,
    seed=42
)

our_cnn_accuracy = cnn_history["test_acc"][-1]

print("\n========== CUSTOM CNN RESULTS ==========")
print("Final Training Loss:", cnn_history["train_loss"][-1])
print("Final Test Accuracy:", our_cnn_accuracy)
print("Accuracy Percentage:", round(our_cnn_accuracy * 100, 2), "%")


# ==========================================
# STANDARD PYTORCH CNN
# ==========================================

torch.manual_seed(42)

reference_cnn = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(16, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Flatten(),
    nn.Dropout(0.2),
    nn.Linear(32 * 7 * 7, 10)
)

reference_cnn_optimizer = optim.Adam(
    reference_cnn.parameters(),
    lr=0.001
)

criterion = nn.CrossEntropyLoss()
reference_cnn_history = []

for epoch in range(15):
    reference_cnn.train()

    permutation = torch.randperm(X_train_cnn.size(0))

    for i in range(0, X_train_cnn.size(0), 128):
        indices = permutation[i:i+128]

        batch_X = X_train_cnn[indices]
        batch_y = y_train[indices]

        reference_cnn_optimizer.zero_grad()

        outputs = reference_cnn(batch_X)
        loss = criterion(outputs, batch_y)

        loss.backward()
        reference_cnn_optimizer.step()

    reference_cnn.eval()

    with torch.no_grad():
        predictions = reference_cnn(X_test_cnn).argmax(dim=1)

        accuracy = (
            predictions == y_test
        ).float().mean().item()

    reference_cnn_history.append(accuracy)

reference_cnn_accuracy = reference_cnn_history[-1]

print("\n========== CNN COMPARISON ==========")
print("Custom CNN:", round(our_cnn_accuracy * 100, 2), "%")
print("PyTorch CNN:", round(reference_cnn_accuracy * 100, 2), "%")

print(
    "Absolute Difference:",
    round(abs(our_cnn_accuracy - reference_cnn_accuracy) * 100, 2),
    "percentage points"
)

# ==========================================
# MULTICLASS LOGISTIC REGRESSION (ONE-vs-REST)
# ==========================================

# Convert PyTorch labels to NumPy
y_train_numpy = y_train.numpy()
y_test_numpy = y_test.numpy()

# Use a subset for faster experimentation
rng = np.random.default_rng(42)
indices = rng.choice(len(X_train), size=10000, replace=False)

X_train_lr = X_train[indices]
y_train_lr = y_train_numpy[indices]

# Custom Logistic Regression with OvR
base_model = LogisticRegression(
    C=1.0,
    solver="sgd",
    lr=0.01,
    n_iter=1000,
    batch_size=256,
    seed=42
)

our_ovr = OneVsRest(base_model)
our_ovr.fit(X_train_lr, y_train_lr)

our_predictions = our_ovr.predict(X_test)
our_accuracy = accuracy_score(y_test_numpy, our_predictions)

# Scikit-learn Logistic Regression with OvR
sk_model = SKOneVsRest(
    SKLogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=42
    )
)

sk_model.fit(X_train_lr, y_train_lr)

sk_predictions = sk_model.predict(X_test)
sk_accuracy = accuracy_score(y_test_numpy, sk_predictions)

# Results
print("\n========== MULTICLASS LOGISTIC REGRESSION ==========")
print("Training Samples:", len(X_train_lr))
print("Testing Samples:", len(X_test))
print("Number of Classes:", len(np.unique(y_train_lr)))

print("Our OvR Accuracy:", our_accuracy)
print("Sklearn OvR Accuracy:", sk_accuracy)

print(
    "Absolute Difference:",
    abs(our_accuracy - sk_accuracy)
)

print("\nCustom Model Accuracy:", round(our_accuracy * 100, 2), "%")
print("Sklearn Accuracy:", round(sk_accuracy * 100, 2), "%")

# ==========================================
# DECISION TREE CLASSIFICATION
# ==========================================

print("\n========== DECISION TREE CLASSIFICATION ==========")

# GINI CRITERION
our_tree_gini = DecisionTreeClassifier(
    criterion="gini",
    max_depth=15
)

our_tree_gini.fit(X_train_lr, y_train_lr)
our_gini_pred = our_tree_gini.predict(X_test)

sk_tree_gini = SKDecisionTree(
    criterion="gini",
    max_depth=15,
    random_state=42
)

sk_tree_gini.fit(X_train_lr, y_train_lr)
sk_gini_pred = sk_tree_gini.predict(X_test)

our_gini_accuracy = accuracy_score(y_test_numpy, our_gini_pred)
sk_gini_accuracy = accuracy_score(y_test_numpy, sk_gini_pred)

print("\n--- GINI ---")
print("Our Accuracy:", round(our_gini_accuracy * 100, 2), "%")
print("Sklearn Accuracy:", round(sk_gini_accuracy * 100, 2), "%")
print("Difference:", abs(our_gini_accuracy - sk_gini_accuracy))


# ENTROPY CRITERION
our_tree_entropy = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=15
)

our_tree_entropy.fit(X_train_lr, y_train_lr)
our_entropy_pred = our_tree_entropy.predict(X_test)

sk_tree_entropy = SKDecisionTree(
    criterion="entropy",
    max_depth=15,
    random_state=42
)

sk_tree_entropy.fit(X_train_lr, y_train_lr)
sk_entropy_pred = sk_tree_entropy.predict(X_test)

our_entropy_accuracy = accuracy_score(y_test_numpy, our_entropy_pred)
sk_entropy_accuracy = accuracy_score(y_test_numpy, sk_entropy_pred)

print("\n--- ENTROPY ---")
print("Our Accuracy:", round(our_entropy_accuracy * 100, 2), "%")
print("Sklearn Accuracy:", round(sk_entropy_accuracy * 100, 2), "%")
print("Difference:", abs(our_entropy_accuracy - sk_entropy_accuracy))


# ==========================================
# MULTICLASS SVM - ONE-vs-REST
# ==========================================

print("\n========== MULTICLASS SVM CLASSIFICATION ==========")

# Convert labels to NumPy
y_train_numpy = y_train.numpy()
y_test_numpy = y_test.numpy()

# Stratified subset of 1,000 training samples
X_svm, _, y_svm, _ = train_test_split(
    X_train,
    y_train_numpy,
    train_size=1000,
    stratify=y_train_numpy,
    random_state=42
)

print("Training Samples:", len(X_svm))
print("Testing Samples:", len(X_test))
print("Number of Classes:", len(np.unique(y_svm)))


# ==========================================
# 1. CUSTOM SVM - SMO
# ==========================================

print("\n--- CUSTOM SVM (SMO) ---")

our_svm_smo = OneVsRest(
    SVC(
        C=1.0,
        kernel="rbf",
        gamma="scale",
        solver="smo",
        max_iter=5000,
        seed=42
    )
)

our_svm_smo.fit(X_svm, y_svm)

our_smo_pred = our_svm_smo.predict(X_test)

our_smo_accuracy = accuracy_score(
    y_test_numpy,
    our_smo_pred
)

print("Custom SMO Accuracy:",
      round(our_smo_accuracy * 100, 2), "%")


# ==========================================
# 2. SKLEARN SVM - SMO REFERENCE
# ==========================================

print("\n--- SKLEARN SVM (SMO REFERENCE) ---")

sk_svm_smo = SKOneVsRest(
    SKSVC(
        C=1.0,
        kernel="rbf",
        gamma="scale"
    )
)

sk_svm_smo.fit(X_svm, y_svm)

sk_smo_pred = sk_svm_smo.predict(X_test)

sk_smo_accuracy = accuracy_score(
    y_test_numpy,
    sk_smo_pred
)

print("Sklearn Reference Accuracy:",
      round(sk_smo_accuracy * 100, 2), "%")


# ==========================================
# 3. CUSTOM SVM - QP
# ==========================================

print("\n--- CUSTOM SVM (QP) ---")

our_svm_qp = OneVsRest(
    SVC(
        C=1.0,
        kernel="rbf",
        gamma="scale",
        solver="qp",
        max_iter=5000,
        seed=42
    )
)

our_svm_qp.fit(X_svm, y_svm)

our_qp_pred = our_svm_qp.predict(X_test)

our_qp_accuracy = accuracy_score(
    y_test_numpy,
    our_qp_pred
)

print("Custom QP Accuracy:",
      round(our_qp_accuracy * 100, 2), "%")


# ==========================================
# 4. SKLEARN SVM - QP REFERENCE
# ==========================================

# Scikit-learn SVC uses its own internal solver.
# It does not expose a separate QP solver option.

print("\n--- SKLEARN SVM REFERENCE FOR QP ---")

sk_svm_qp = SKOneVsRest(
    SKSVC(
        C=1.0,
        kernel="rbf",
        gamma="scale"
    )
)

sk_svm_qp.fit(X_svm, y_svm)

sk_qp_pred = sk_svm_qp.predict(X_test)

sk_qp_accuracy = accuracy_score(
    y_test_numpy,
    sk_qp_pred
)

print("Sklearn Reference Accuracy:",
      round(sk_qp_accuracy * 100, 2), "%")


# ==========================================
# 5. FINAL COMPARISON
# ==========================================

print("\n========== FINAL SVM COMPARISON ==========")

print("\nSMO:")
print("Custom SVM:", round(our_smo_accuracy * 100, 2), "%")
print("Sklearn:", round(sk_smo_accuracy * 100, 2), "%")
print("Difference:",
      round(abs(our_smo_accuracy - sk_smo_accuracy) * 100, 4),
      "percentage points")

print("\nQP:")
print("Custom SVM:", round(our_qp_accuracy * 100, 2), "%")
print("Sklearn Reference:", round(sk_qp_accuracy * 100, 2), "%")
print("Difference:",
      round(abs(our_qp_accuracy - sk_qp_accuracy) * 100, 4),
      "percentage points")



# ==========================================
# FASHION-MNIST VISUALIZATION DASHBOARD
# ==========================================

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import accuracy_score, confusion_matrix

os.makedirs("results", exist_ok=True)

# ==========================================
# 1. GENERATE NEURAL NETWORK PREDICTIONS
# ==========================================

our_ffn.eval()
reference_ffn.eval()
our_cnn.eval()
reference_cnn.eval()

with torch.no_grad():

    # Custom FFN
    custom_ffn_pred = (
        our_ffn(X_test_ffn)
        .argmax(dim=1)
        .cpu()
        .numpy()
    )

    # Reference FFN
    reference_ffn_pred = (
        reference_ffn(X_test_ffn)
        .argmax(dim=1)
        .cpu()
        .numpy()
    )

    # Custom CNN
    custom_cnn_pred = (
        our_cnn(X_test_cnn)
        .argmax(dim=1)
        .cpu()
        .numpy()
    )

    # Reference CNN
    reference_cnn_pred = (
        reference_cnn(X_test_cnn)
        .argmax(dim=1)
        .cpu()
        .numpy()
    )

# Actual labels
actual_labels = y_test_numpy

# ==========================================
# 2. MODEL ACCURACY COMPARISON
# ==========================================

model_names = [
    "FFN",
    "CNN",
    "Logistic Regression",
    "Tree Gini",
    "Tree Entropy",
    "SVM SMO",
    "SVM QP"
]

custom_predictions = [
    custom_ffn_pred,
    custom_cnn_pred,
    our_predictions,
    our_gini_pred,
    our_entropy_pred,
    our_smo_pred,
    our_qp_pred
]

reference_predictions = [
    reference_ffn_pred,
    reference_cnn_pred,
    sk_predictions,
    sk_gini_pred,
    sk_entropy_pred,
    sk_smo_pred,
    sk_qp_pred
]

custom_accuracies = [
    accuracy_score(actual_labels, pred) * 100
    for pred in custom_predictions
]

reference_accuracies = [
    accuracy_score(actual_labels, pred) * 100
    for pred in reference_predictions
]

# ==========================================
# 3. FASHION-MNIST CLASS NAMES
# ==========================================

class_names = [
    "T-shirt/Top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle Boot"
]

# ==========================================
# 4. CREATE DASHBOARD
# ==========================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(20, 12)
)

fig.suptitle(
    "FASHION-MNIST - DEEP LEARNING AND ML DASHBOARD",
    fontsize=19,
    fontweight="bold"
)

# ------------------------------------------
# GRAPH 1: MODEL ACCURACY COMPARISON
# ------------------------------------------

ax = axes[0, 0]

x = np.arange(len(model_names))
width = 0.35

ax.bar(
    x - width / 2,
    custom_accuracies,
    width,
    label="Custom"
)

ax.bar(
    x + width / 2,
    reference_accuracies,
    width,
    label="Reference"
)

ax.set_title("Model Accuracy Comparison")
ax.set_ylabel("Accuracy (%)")
ax.set_xticks(x)
ax.set_xticklabels(
    model_names,
    rotation=40,
    ha="right"
)
ax.set_ylim(0, 105)
ax.legend()
ax.grid(axis="y", alpha=0.3)

# ------------------------------------------
# GRAPH 2: TRAINING LOSS
# ------------------------------------------

ax = axes[0, 1]

epochs = range(1, len(history["train_loss"]) + 1)

ax.plot(
    epochs,
    history["train_loss"],
    marker="o",
    markersize=3,
    label="Custom FFN"
)

cnn_epochs = range(1, len(cnn_history["train_loss"]) + 1)

ax.plot(
    cnn_epochs,
    cnn_history["train_loss"],
    marker="s",
    markersize=3,
    label="Custom CNN"
)

ax.set_title("Training Loss per Epoch")
ax.set_xlabel("Epoch")
ax.set_ylabel("Training Loss")
ax.legend()
ax.grid(alpha=0.3)

# ------------------------------------------
# GRAPH 3: TEST ACCURACY PER EPOCH
# ------------------------------------------

ax = axes[0, 2]

epoch_values = range(1, len(history["test_acc"]) + 1)

ax.plot(
    epoch_values,
    np.array(history["test_acc"]) * 100,
    marker="o",
    markersize=3,
    label="Custom FFN"
)

ax.plot(
    range(1, len(reference_history) + 1),
    np.array(reference_history) * 100,
    marker="s",
    markersize=3,
    label="Reference FFN"
)

ax.plot(
    range(1, len(cnn_history["test_acc"]) + 1),
    np.array(cnn_history["test_acc"]) * 100,
    marker="^",
    markersize=3,
    label="Custom CNN"
)

ax.plot(
    range(1, len(reference_cnn_history) + 1),
    np.array(reference_cnn_history) * 100,
    marker="D",
    markersize=3,
    label="Reference CNN"
)

ax.set_title("Test Accuracy per Epoch")
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy (%)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# ------------------------------------------
# GRAPH 4: CNN CONFUSION MATRIX
# ------------------------------------------

ax = axes[1, 0]

cnn_cm = confusion_matrix(
    actual_labels,
    custom_cnn_pred
)

sns.heatmap(
    cnn_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    ax=ax
)

ax.set_title("Custom CNN - Confusion Matrix")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

plt.setp(
    ax.get_xticklabels(),
    rotation=45,
    ha="right",
    fontsize=8
)

plt.setp(
    ax.get_yticklabels(),
    rotation=0,
    fontsize=8
)

# ------------------------------------------
# GRAPH 5: FFN CONFUSION MATRIX
# ------------------------------------------

ax = axes[1, 1]

ffn_cm = confusion_matrix(
    actual_labels,
    custom_ffn_pred
)

sns.heatmap(
    ffn_cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=class_names,
    yticklabels=class_names,
    ax=ax
)

ax.set_title("Custom FFN - Confusion Matrix")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

plt.setp(
    ax.get_xticklabels(),
    rotation=45,
    ha="right",
    fontsize=8
)

plt.setp(
    ax.get_yticklabels(),
    rotation=0,
    fontsize=8
)

# ------------------------------------------
# GRAPH 6: CLASS-WISE CNN ACCURACY
# ------------------------------------------

ax = axes[1, 2]

class_accuracies = []

for class_id in range(10):

    mask = actual_labels == class_id

    class_accuracy = np.mean(
        custom_cnn_pred[mask] == actual_labels[mask]
    ) * 100

    class_accuracies.append(class_accuracy)

ax.barh(
    class_names,
    class_accuracies
)

ax.set_title("CNN - Class-wise Accuracy")
ax.set_xlabel("Accuracy (%)")
ax.set_xlim(0, 105)
ax.grid(axis="x", alpha=0.3)

for i, value in enumerate(class_accuracies):
    ax.text(
        value + 1,
        i,
        f"{value:.1f}%",
        va="center",
        fontsize=8
    )

# ==========================================
# 5. SAVE DASHBOARD
# ==========================================

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig(
    "results/fashion_mnist_dashboard.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\n====================================")
print("FASHION-MNIST DASHBOARD GENERATED")
print("====================================")

print("Custom FFN:",
      round(custom_accuracies[0], 2), "%")

print("Custom CNN:",
      round(custom_accuracies[1], 2), "%")

print("Dashboard saved at:")
print("results/fashion_mnist_dashboard.png")
