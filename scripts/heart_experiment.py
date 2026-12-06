
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("datasets/heart.csv")

# Separate input features and target
X = df.drop(columns=["target"]).values
y = df["target"].values

print("Features shape:", X.shape)
print("Target shape:", y.shape)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

print("\nTraining labels:", np.unique(y_train, return_counts=True))
print("Testing labels:", np.unique(y_test, return_counts=True))
from mlscratch.numpy_ml.linear_models import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Train your Logistic Regression model
model = LogisticRegression(
    C=1.0,
    solver="newton",
    max_newton_iter=100
)

model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
print("\n===== YOUR LOGISTIC REGRESSION =====")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

from sklearn.linear_model import LogisticRegression as SKLogisticRegression

# Scikit-learn Logistic Regression
sk_model = SKLogisticRegression(
    C=1.0,
    max_iter=2000,
    random_state=42
)

sk_model.fit(X_train, y_train)
sk_pred = sk_model.predict(X_test)

# Comparison
our_accuracy = accuracy_score(y_test, y_pred)
sk_accuracy = accuracy_score(y_test, sk_pred)

print("\n===== LOGISTIC REGRESSION COMPARISON =====")
print(f"{'Model':<30} {'Accuracy':>12}")
print("-" * 45)
print(f"{'Our Logistic Regression':<30} {our_accuracy:>12.4f}")
print(f"{'Scikit-learn Logistic':<30} {sk_accuracy:>12.4f}")
print(f"{'Absolute Difference':<30} {abs(our_accuracy - sk_accuracy):>12.4f}")

from mlscratch.numpy_ml.svm import SVC
from sklearn.svm import SVC as SKSVC

# Your SVM implementation (SMO)
our_svm = SVC(
    C=1.0,
    kernel="rbf",
    gamma="scale",
    solver="smo",
    max_iter=100000
)

our_svm.fit(X_train, y_train)
our_svm_pred = our_svm.predict(X_test)

# Scikit-learn SVM
sk_svm = SKSVC(
    C=1.0,
    kernel="rbf",
    gamma="scale"
)

sk_svm.fit(X_train, y_train)
sk_svm_pred = sk_svm.predict(X_test)

# Comparison
our_svm_acc = accuracy_score(y_test, our_svm_pred)
sk_svm_acc = accuracy_score(y_test, sk_svm_pred)

print("\n===== SVM COMPARISON =====")
print(f"{'Model':<30} {'Accuracy':>12}")
print("-" * 45)
print(f"{'Our SVM (SMO)':<30} {our_svm_acc:>12.4f}")
print(f"{'Scikit-learn SVM':<30} {sk_svm_acc:>12.4f}")
print(f"{'Absolute Difference':<30} {abs(our_svm_acc - sk_svm_acc):>12.4f}")

from mlscratch.numpy_ml.decision_tree import DecisionTreeClassifier
from sklearn.tree import DecisionTreeClassifier as SKDecisionTree

# Your Decision Tree
our_tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5
)

our_tree.fit(X_train, y_train)
our_tree_pred = our_tree.predict(X_test)

# Scikit-learn Decision Tree
sk_tree = SKDecisionTree(
    criterion="gini",
    max_depth=5,
    random_state=42
)

sk_tree.fit(X_train, y_train)
sk_tree_pred = sk_tree.predict(X_test)

# Comparison
our_tree_acc = accuracy_score(y_test, our_tree_pred)
sk_tree_acc = accuracy_score(y_test, sk_tree_pred)

print("\n===== DECISION TREE COMPARISON =====")
print(f"{'Model':<30} {'Accuracy':>12}")
print("-" * 45)
print(f"{'Our Decision Tree':<30} {our_tree_acc:>12.4f}")
print(f"{'Scikit-learn Decision Tree':<30} {sk_tree_acc:>12.4f}")
print(f"{'Absolute Difference':<30} {abs(our_tree_acc - sk_tree_acc):>12.4f}")

import torch
from mlscratch.torch_dl import FeedForwardNet, Adam
from mlscratch.torch_dl.train import train_classifier

# Convert dataset to PyTorch tensors
Xtr = torch.tensor(X_train, dtype=torch.float32)
Xte = torch.tensor(X_test, dtype=torch.float32)

ytr = torch.tensor(y_train, dtype=torch.long)
yte = torch.tensor(y_test, dtype=torch.long)

# Your FeedForward Neural Network
torch.manual_seed(42)

our_ffn = FeedForwardNet(
    in_dim=13,
    hidden_dims=[64, 32],
    out_dim=2,
    activation="relu",
    dropout=0.2
)

# Your custom Adam optimizer
our_optimizer = Adam(our_ffn.parameters(), lr=0.001)

# Train using your existing training function
history = train_classifier(
    our_ffn,
    our_optimizer,
    Xtr, ytr,
    Xte, yte,
    epochs=30,
    batch_size=32,
    seed=42
)

# Final evaluation
our_ffn_accuracy = history["test_acc"][-1]

print("\n===== YOUR FEEDFORWARD NEURAL NETWORK =====")
print("Final Training Loss:", history["train_loss"][-1])
print("Test Accuracy:", our_ffn_accuracy)

import torch.nn as nn
import torch.optim as optim

# Standard PyTorch reference model
torch.manual_seed(42)

reference_ffn = nn.Sequential(
    nn.Linear(13, 64),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(32, 2)
)

reference_optimizer = optim.Adam(
    reference_ffn.parameters(),
    lr=0.001
)

criterion = nn.CrossEntropyLoss()

# Train reference model
reference_history = []

for epoch in range(30):
    reference_ffn.train()

    permutation = torch.randperm(Xtr.size(0))

    for i in range(0, Xtr.size(0), 32):
        indices = permutation[i:i + 32]

        batch_X = Xtr[indices]
        batch_y = ytr[indices]

        reference_optimizer.zero_grad()

        outputs = reference_ffn(batch_X)
        loss = criterion(outputs, batch_y)

        loss.backward()
        reference_optimizer.step()

    reference_ffn.eval()

    with torch.no_grad():
        predictions = reference_ffn(Xte).argmax(dim=1)
        accuracy = (predictions == yte).float().mean().item()

    reference_history.append(accuracy)

# Final comparison
reference_accuracy = reference_history[-1]

print("\n===== FFN COMPARISON =====")
print(f"Our Custom FFN:       {our_ffn_accuracy:.4f}")
print(f"Standard PyTorch FFN: {reference_accuracy:.4f}")
print(f"Absolute Difference:  {abs(our_ffn_accuracy - reference_accuracy):.4f}")


# ==========================================
# 7. LOGISTIC REGRESSION - SGD AND ADAM
# ==========================================

from sklearn.linear_model import LogisticRegression as SKLogisticRegression

for solver in ["sgd", "adam"]:

    our_model = LogisticRegression(
        C=1.0,
        solver=solver,
        lr=0.01 if solver == "sgd" else 0.01,
        n_iter=5000,
        batch_size=64,
        seed=42
    )

    our_model.fit(X_train, y_train)
    our_pred = our_model.predict(X_test)

    sk_model = SKLogisticRegression(
        C=1.0,
        max_iter=2000,
        random_state=42
    )

    sk_model.fit(X_train, y_train)
    sk_pred = sk_model.predict(X_test)

    our_acc = accuracy_score(y_test, our_pred)
    sk_acc = accuracy_score(y_test, sk_pred)

    print(f"\n===== LOGISTIC REGRESSION ({solver.upper()}) =====")
    print("Our Accuracy:", our_acc)
    print("Sklearn Accuracy:", sk_acc)
    print("Absolute Difference:", abs(our_acc - sk_acc))


# ==========================================
# 8. SVM - QP SOLVER
# ==========================================

our_svm_qp = SVC(
    C=1.0,
    kernel="rbf",
    gamma="scale",
    solver="qp",
    max_iter=50000
)

our_svm_qp.fit(X_train, y_train)
our_qp_pred = our_svm_qp.predict(X_test)

sk_svm_qp = SKSVC(
    C=1.0,
    kernel="rbf",
    gamma="scale"
)

sk_svm_qp.fit(X_train, y_train)
sk_qp_pred = sk_svm_qp.predict(X_test)

our_qp_acc = accuracy_score(y_test, our_qp_pred)
sk_qp_acc = accuracy_score(y_test, sk_qp_pred)

print("\n===== SVM (QP) =====")
print("Our QP Accuracy:", our_qp_acc)
print("Sklearn Accuracy:", sk_qp_acc)
print("Absolute Difference:", abs(our_qp_acc - sk_qp_acc))


# ==========================================
# 9. DECISION TREE - ENTROPY
# ==========================================

our_entropy_tree = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=5
)

our_entropy_tree.fit(X_train, y_train)
our_entropy_pred = our_entropy_tree.predict(X_test)

sk_entropy_tree = SKDecisionTree(
    criterion="entropy",
    max_depth=5,
    random_state=42
)

sk_entropy_tree.fit(X_train, y_train)
sk_entropy_pred = sk_entropy_tree.predict(X_test)

our_entropy_acc = accuracy_score(y_test, our_entropy_pred)
sk_entropy_acc = accuracy_score(y_test, sk_entropy_pred)

print("\n===== DECISION TREE (ENTROPY) =====")
print("Our Entropy Tree Accuracy:", our_entropy_acc)
print("Sklearn Entropy Tree Accuracy:", sk_entropy_acc)
print("Absolute Difference:", abs(our_entropy_acc - sk_entropy_acc))


# ==========================================
# 10. HEART DISEASE VISUALIZATION DASHBOARD
# ==========================================

import os
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# Create results folder
os.makedirs("results", exist_ok=True)

# ------------------------------------------
# 1. Collect actual model predictions
# ------------------------------------------

# Reuse predictions already generated above
our_ffn.eval()

with torch.no_grad():
    ffn_predictions = our_ffn(Xte).argmax(dim=1).cpu().numpy()

predictions = {
    "Logistic Regression": y_pred,
    "SVM (SMO)": our_svm_pred,
    "SVM (QP)": our_qp_pred,
    "Decision Tree (Gini)": our_tree_pred,
    "Decision Tree (Entropy)": our_entropy_pred,
    "FFN": ffn_predictions
}

# Reference predictions
reference_predictions = {
    "Logistic Regression": sk_pred,
    "SVM (SMO)": sk_svm_pred,
    "SVM (QP)": sk_qp_pred,
    "Decision Tree (Gini)": sk_tree_pred,
    "Decision Tree (Entropy)": sk_entropy_pred,
}

# ------------------------------------------
# 2. Calculate actual accuracies
# ------------------------------------------

model_names = list(predictions.keys())

custom_accuracies = [
    accuracy_score(y_test, predictions[name]) * 100
    for name in model_names
]

reference_accuracies = [
    accuracy_score(y_test, reference_predictions[name]) * 100
    if name in reference_predictions else np.nan
    for name in model_names
]

# ------------------------------------------
# 3. Create dashboard
# ------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(16, 11))

fig.suptitle(
    "HEART DISEASE CLASSIFICATION - MODEL DASHBOARD",
    fontsize=17,
    fontweight="bold"
)

# ------------------------------------------
# GRAPH 1: Model accuracy comparison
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

valid_indices = [
    i for i, value in enumerate(reference_accuracies)
    if not np.isnan(value)
]

ax.bar(
    [i + width / 2 for i in valid_indices],
    [reference_accuracies[i] for i in valid_indices],
    width,
    label="Scikit-learn"
)

ax.set_title("Model Accuracy Comparison")
ax.set_ylabel("Accuracy (%)")
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=35, ha="right")
ax.set_ylim(0, 105)
ax.legend()
ax.grid(axis="y", alpha=0.3)

# ------------------------------------------
# GRAPH 2: FFN training curves
# ------------------------------------------

ax = axes[0, 1]

epochs = range(1, len(history["train_loss"]) + 1)

ax.plot(
    epochs,
    history["train_loss"],
    marker="o",
    markersize=3,
    label="Training Loss"
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Training Loss")
ax.set_title("FFN Training Loss")
ax.grid(alpha=0.3)

# Add test accuracy on second y-axis
ax2 = ax.twinx()

ax2.plot(
    epochs,
    np.array(history["test_acc"]) * 100,
    linestyle="--",
    marker="s",
    markersize=3,
    label="Test Accuracy"
)

ax2.set_ylabel("Test Accuracy (%)")

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

ax.legend(
    lines1 + lines2,
    labels1 + labels2,
    loc="center right"
)

# ------------------------------------------
# GRAPH 3: Confusion matrices
# ------------------------------------------

ax = axes[1, 0]

cm = confusion_matrix(y_test, predictions["SVM (SMO)"])

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    ax=ax
)

ax.set_title("SVM (SMO) - Confusion Matrix")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

# ------------------------------------------
# GRAPH 4: Classification metrics
# ------------------------------------------

ax = axes[1, 1]

metric_names = ["Precision", "Recall", "F1-score"]

metric_values = [
    precision_score(
        y_test, predictions["SVM (SMO)"],
        zero_division=0
    ),
    recall_score(
        y_test, predictions["SVM (SMO)"],
        zero_division=0
    ),
    f1_score(
        y_test, predictions["SVM (SMO)"],
        zero_division=0
    )
]

bars = ax.bar(metric_names, metric_values)

ax.set_title("SVM (SMO) - Classification Metrics")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.1)
ax.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, metric_values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.3f}",
        ha="center",
        va="bottom"
    )

# ------------------------------------------
# Save dashboard
# ------------------------------------------

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig(
    "results/heart_disease_dashboard.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nHeart Disease dashboard saved successfully!")
print("Location: results/heart_disease_dashboard.png")
