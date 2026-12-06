import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

from mlscratch.numpy_ml.linear_models import LogisticRegression
from mlscratch.numpy_ml.multiclass import OneVsRest
from mlscratch.numpy_ml.decision_tree import DecisionTreeClassifier
from mlscratch.numpy_ml.svm import SVC
from mlscratch.torch_dl import FeedForwardNet, SimpleCNN, Adam
from mlscratch.torch_dl.train import train_classifier

from sklearn.linear_model import LogisticRegression as SKLogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.tree import DecisionTreeClassifier as SKDecisionTree
from sklearn.svm import SVC as SKSVC


# =========================================================
# 1. LOAD AND PREPROCESS DIGITS DATASET
# =========================================================

df = pd.read_csv("datasets/digits/digits.csv")

X = df.drop(columns=["label"]).values.astype(np.float32) / 16.0
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)
print("Classes:", np.unique(y_train))


# =========================================================
# 2. LOGISTIC REGRESSION - CUSTOM VS SCIKIT-LEARN
# =========================================================

our_lr = OneVsRest(
    LogisticRegression(
        C=1.0,
        solver="newton",
        n_iter=1000,
        seed=42
    )
)
our_lr.fit(X_train_scaled, y_train)
our_lr_pred = our_lr.predict(X_test_scaled)

sk_lr = OneVsRestClassifier(
    SKLogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=42
    )
)
sk_lr.fit(X_train_scaled, y_train)
sk_lr_pred = sk_lr.predict(X_test_scaled)

our_lr_acc = accuracy_score(y_test, our_lr_pred)
sk_lr_acc = accuracy_score(y_test, sk_lr_pred)

print("\n========== LOGISTIC REGRESSION ==========")
print("Custom Accuracy:", round(our_lr_acc * 100, 2), "%")
print("Sklearn Accuracy:", round(sk_lr_acc * 100, 2), "%")


# =========================================================
# 3. DECISION TREE - GINI
# =========================================================

our_tree_gini = DecisionTreeClassifier(
    criterion="gini",
    max_depth=10
)
our_tree_gini.fit(X_train_scaled, y_train)
our_gini_pred = our_tree_gini.predict(X_test_scaled)

sk_tree_gini = SKDecisionTree(
    criterion="gini",
    max_depth=10,
    random_state=42
)
sk_tree_gini.fit(X_train_scaled, y_train)
sk_gini_pred = sk_tree_gini.predict(X_test_scaled)

our_gini_acc = accuracy_score(y_test, our_gini_pred)
sk_gini_acc = accuracy_score(y_test, sk_gini_pred)

print("\n========== DECISION TREE GINI ==========")
print("Custom Accuracy:", round(our_gini_acc * 100, 2), "%")
print("Sklearn Accuracy:", round(sk_gini_acc * 100, 2), "%")


# =========================================================
# 4. DECISION TREE - ENTROPY
# =========================================================

our_tree_entropy = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=10
)
our_tree_entropy.fit(X_train_scaled, y_train)
our_entropy_pred = our_tree_entropy.predict(X_test_scaled)

sk_tree_entropy = SKDecisionTree(
    criterion="entropy",
    max_depth=10,
    random_state=42
)
sk_tree_entropy.fit(X_train_scaled, y_train)
sk_entropy_pred = sk_tree_entropy.predict(X_test_scaled)

our_entropy_acc = accuracy_score(y_test, our_entropy_pred)
sk_entropy_acc = accuracy_score(y_test, sk_entropy_pred)

print("\n========== DECISION TREE ENTROPY ==========")
print("Custom Accuracy:", round(our_entropy_acc * 100, 2), "%")
print("Sklearn Accuracy:", round(sk_entropy_acc * 100, 2), "%")


# =========================================================
# 5. SVM - SMO
# =========================================================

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
our_svm_smo.fit(X_train_scaled, y_train)
our_smo_pred = our_svm_smo.predict(X_test_scaled)
our_smo_acc = accuracy_score(y_test, our_smo_pred)

sk_svm_smo = OneVsRestClassifier(
    SKSVC(C=1.0, kernel="rbf", gamma="scale")
)
sk_svm_smo.fit(X_train_scaled, y_train)
sk_smo_pred = sk_svm_smo.predict(X_test_scaled)
sk_smo_acc = accuracy_score(y_test, sk_smo_pred)

print("\n========== SVM SMO ==========")
print("Custom Accuracy:", round(our_smo_acc * 100, 2), "%")
print("Sklearn Accuracy:", round(sk_smo_acc * 100, 2), "%")


# =========================================================
# 6. SVM - QP
# =========================================================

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
our_svm_qp.fit(X_train_scaled, y_train)
our_qp_pred = our_svm_qp.predict(X_test_scaled)
our_qp_acc = accuracy_score(y_test, our_qp_pred)

# Scikit-learn SVC is used as the reference implementation.
# It does not expose a separate QP solver setting.
sk_svm_qp = OneVsRestClassifier(
    SKSVC(C=1.0, kernel="rbf", gamma="scale")
)
sk_svm_qp.fit(X_train_scaled, y_train)
sk_qp_pred = sk_svm_qp.predict(X_test_scaled)
sk_qp_acc = accuracy_score(y_test, sk_qp_pred)

print("\n========== SVM QP ==========")
print("Custom Accuracy:", round(our_qp_acc * 100, 2), "%")
print("Sklearn SVC Reference:", round(sk_qp_acc * 100, 2), "%")


# =========================================================
# 7. CONVERT DATA TO PYTORCH TENSORS
# =========================================================

X_train_torch = torch.tensor(X_train, dtype=torch.float32)
X_test_torch = torch.tensor(X_test, dtype=torch.float32)
y_train_torch = torch.tensor(y_train, dtype=torch.long)
y_test_torch = torch.tensor(y_test, dtype=torch.long)


# =========================================================
# 8. CUSTOM FFN
# =========================================================

torch.manual_seed(42)

our_ffn = FeedForwardNet(
    in_dim=64,
    hidden_dims=[128, 64],
    out_dim=10,
    activation="relu",
    dropout=0.2
)

ffn_optimizer = Adam(our_ffn.parameters(), lr=0.001)

ffn_history = train_classifier(
    our_ffn,
    ffn_optimizer,
    X_train_torch,
    y_train_torch,
    X_test_torch,
    y_test_torch,
    epochs=30,
    batch_size=64,
    seed=42
)

our_ffn.eval()
with torch.no_grad():
    our_ffn_pred = (
        our_ffn(X_test_torch).argmax(dim=1).cpu().numpy()
    )

our_ffn_acc = accuracy_score(y_test, our_ffn_pred)

print("\n========== CUSTOM FFN ==========")
print("Accuracy:", round(our_ffn_acc * 100, 2), "%")


# =========================================================
# 9. REFERENCE PYTORCH FFN
# =========================================================

torch.manual_seed(42)

sk_ffn = nn.Sequential(
    nn.Linear(64, 128),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(64, 10)
)

criterion = nn.CrossEntropyLoss()
sk_ffn_optimizer = torch.optim.Adam(sk_ffn.parameters(), lr=0.001)

train_loader = DataLoader(
    TensorDataset(X_train_torch, y_train_torch),
    batch_size=64,
    shuffle=True
)

reference_ffn_history = {
    "train_loss": [],
    "test_acc": []
}

for epoch in range(30):
    sk_ffn.train()
    running_loss = 0.0
    batches = 0

    for xb, yb in train_loader:
        sk_ffn_optimizer.zero_grad()
        output = sk_ffn(xb)
        loss = criterion(output, yb)
        loss.backward()
        sk_ffn_optimizer.step()

        running_loss += loss.item()
        batches += 1

    reference_ffn_history["train_loss"].append(
        running_loss / max(batches, 1)
    )

    sk_ffn.eval()
    with torch.no_grad():
        epoch_pred = sk_ffn(X_test_torch).argmax(dim=1)
        epoch_acc = (epoch_pred == y_test_torch).float().mean().item()

    reference_ffn_history["test_acc"].append(epoch_acc)

sk_ffn.eval()
with torch.no_grad():
    sk_ffn_pred = sk_ffn(X_test_torch).argmax(dim=1).cpu().numpy()

sk_ffn_acc = accuracy_score(y_test, sk_ffn_pred)

print("\n========== FFN COMPARISON ==========")
print("Custom FFN:", round(our_ffn_acc * 100, 2), "%")
print("PyTorch FFN:", round(sk_ffn_acc * 100, 2), "%")


# =========================================================
# 10. RESHAPE DATA FOR CNN
# =========================================================

X_train_cnn = X_train_torch.reshape(-1, 1, 8, 8)
X_test_cnn = X_test_torch.reshape(-1, 1, 8, 8)

print("\nCNN Training Shape:", X_train_cnn.shape)
print("CNN Testing Shape:", X_test_cnn.shape)


# =========================================================
# 11. CUSTOM CNN
# =========================================================

torch.manual_seed(42)

our_cnn = SimpleCNN(
    in_channels=1,
    num_classes=10,
    channels=(16, 32),
    image_size=8,
    dropout=0.2
)

cnn_optimizer = Adam(our_cnn.parameters(), lr=0.001)

cnn_history = train_classifier(
    our_cnn,
    cnn_optimizer,
    X_train_cnn,
    y_train_torch,
    X_test_cnn,
    y_test_torch,
    epochs=30,
    batch_size=64,
    seed=42
)

our_cnn.eval()
with torch.no_grad():
    our_cnn_pred = (
        our_cnn(X_test_cnn).argmax(dim=1).cpu().numpy()
    )

our_cnn_acc = accuracy_score(y_test, our_cnn_pred)

print("\n========== CUSTOM CNN ==========")
print("Accuracy:", round(our_cnn_acc * 100, 2), "%")


# =========================================================
# 12. REFERENCE PYTORCH CNN
# =========================================================

torch.manual_seed(42)

sk_cnn = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(32 * 2 * 2, 64),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(64, 10)
)

sk_cnn_optimizer = torch.optim.Adam(sk_cnn.parameters(), lr=0.001)

cnn_loader = DataLoader(
    TensorDataset(X_train_cnn, y_train_torch),
    batch_size=64,
    shuffle=True
)

reference_cnn_history = {
    "train_loss": [],
    "test_acc": []
}

for epoch in range(30):
    sk_cnn.train()
    running_loss = 0.0
    batches = 0

    for xb, yb in cnn_loader:
        sk_cnn_optimizer.zero_grad()
        output = sk_cnn(xb)
        loss = criterion(output, yb)
        loss.backward()
        sk_cnn_optimizer.step()

        running_loss += loss.item()
        batches += 1

    reference_cnn_history["train_loss"].append(
        running_loss / max(batches, 1)
    )

    sk_cnn.eval()
    with torch.no_grad():
        epoch_pred = sk_cnn(X_test_cnn).argmax(dim=1)
        epoch_acc = (epoch_pred == y_test_torch).float().mean().item()

    reference_cnn_history["test_acc"].append(epoch_acc)

sk_cnn.eval()
with torch.no_grad():
    sk_cnn_pred = sk_cnn(X_test_cnn).argmax(dim=1).cpu().numpy()

sk_cnn_acc = accuracy_score(y_test, sk_cnn_pred)

print("\n========== CNN COMPARISON ==========")
print("Custom CNN:", round(our_cnn_acc * 100, 2), "%")
print("PyTorch CNN:", round(sk_cnn_acc * 100, 2), "%")


# =========================================================
# 13. FINAL MODEL RESULTS
# =========================================================

model_results = {
    "Logistic Regression": (our_lr_pred, sk_lr_pred),
    "Decision Tree Gini": (our_gini_pred, sk_gini_pred),
    "Decision Tree Entropy": (our_entropy_pred, sk_entropy_pred),
    "SVM SMO": (our_smo_pred, sk_smo_pred),
    "SVM QP": (our_qp_pred, sk_qp_pred),
    "FFN": (our_ffn_pred, sk_ffn_pred),
    "CNN": (our_cnn_pred, sk_cnn_pred)
}

print("\n========== FINAL ACCURACY COMPARISON ==========")
for name, (custom_pred, reference_pred) in model_results.items():
    custom_acc = accuracy_score(y_test, custom_pred) * 100
    reference_acc = accuracy_score(y_test, reference_pred) * 100
    print(
        f"{name:<25} Custom: {custom_acc:6.2f}% "
        f"Reference: {reference_acc:6.2f}%"
    )


# =========================================================
# 14. DIGITS VISUALIZATION DASHBOARD
# =========================================================

os.makedirs("results", exist_ok=True)

model_names = list(model_results.keys())

custom_accuracies = [
    accuracy_score(y_test, model_results[name][0]) * 100
    for name in model_names
]

reference_accuracies = [
    accuracy_score(y_test, model_results[name][1]) * 100
    for name in model_names
]

fig, axes = plt.subplots(2, 3, figsize=(19, 12))

fig.suptitle(
    "DIGITS DATASET - MODEL EVALUATION DASHBOARD",
    fontsize=19,
    fontweight="bold"
)

# GRAPH 1: Custom vs reference accuracy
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
ax.set_xticklabels(model_names, rotation=40, ha="right")
ax.set_ylim(0, 105)
ax.legend()
ax.grid(axis="y", alpha=0.3)

# GRAPH 2: FFN training loss
ax = axes[0, 1]
ax.plot(
    range(1, len(ffn_history["train_loss"]) + 1),
    ffn_history["train_loss"],
    marker="o",
    markersize=3,
    label="Custom FFN"
)
ax.plot(
    range(1, len(reference_ffn_history["train_loss"]) + 1),
    reference_ffn_history["train_loss"],
    marker="s",
    markersize=3,
    label="PyTorch FFN"
)
ax.set_title("FFN Training Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.legend()
ax.grid(alpha=0.3)

# GRAPH 3: CNN training loss
ax = axes[0, 2]
ax.plot(
    range(1, len(cnn_history["train_loss"]) + 1),
    cnn_history["train_loss"],
    marker="o",
    markersize=3,
    label="Custom CNN"
)
ax.plot(
    range(1, len(reference_cnn_history["train_loss"]) + 1),
    reference_cnn_history["train_loss"],
    marker="s",
    markersize=3,
    label="PyTorch CNN"
)
ax.set_title("CNN Training Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.legend()
ax.grid(alpha=0.3)

# GRAPH 4: CNN confusion matrix
ax = axes[1, 0]
cnn_cm = confusion_matrix(y_test, our_cnn_pred, labels=np.arange(10))
sns.heatmap(
    cnn_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    ax=ax
)
ax.set_title("Custom CNN - Confusion Matrix")
ax.set_xlabel("Predicted Digit")
ax.set_ylabel("Actual Digit")

# GRAPH 5: FFN confusion matrix
ax = axes[1, 1]
ffn_cm = confusion_matrix(y_test, our_ffn_pred, labels=np.arange(10))
sns.heatmap(
    ffn_cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    cbar=False,
    ax=ax
)
ax.set_title("Custom FFN - Confusion Matrix")
ax.set_xlabel("Predicted Digit")
ax.set_ylabel("Actual Digit")

# GRAPH 6: CNN class-wise accuracy
ax = axes[1, 2]
class_accuracies = []

for digit in range(10):
    mask = y_test == digit
    score = np.mean(our_cnn_pred[mask] == y_test[mask]) * 100
    class_accuracies.append(score)

ax.bar(range(10), class_accuracies)
ax.set_title("CNN - Digit-wise Accuracy")
ax.set_xlabel("Digit")
ax.set_ylabel("Accuracy (%)")
ax.set_xticks(range(10))
ax.set_ylim(0, 105)
ax.grid(axis="y", alpha=0.3)

for digit, score in enumerate(class_accuracies):
    ax.text(digit, score + 1, f"{score:.1f}%", ha="center", fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.95])

dashboard_path = "results/digits_dashboard.png"
plt.savefig(dashboard_path, dpi=300, bbox_inches="tight")
plt.show()

print("\n======================================")
print("DIGITS DASHBOARD GENERATED SUCCESSFULLY")
print("======================================")
print("Saved:", dashboard_path)
