
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report

from sklearn.linear_model import LogisticRegression as SKLogisticRegression
from sklearn.svm import SVC as SKSVC
from sklearn.tree import DecisionTreeClassifier as SKDecisionTree

from mlscratch.numpy_ml.linear_models import LogisticRegression
from mlscratch.numpy_ml.svm import SVC
from mlscratch.numpy_ml.decision_tree import DecisionTreeClassifier


# ==================================================
# 1. LOAD DATASET
# ==================================================

df = pd.read_csv("datasets/adult.csv")

# Handle missing-value markers
df = df.replace("?", "Unknown")

# Separate features and target
X = df.drop(columns=["income"])
y = df["income"].map({
    "<=50K": 0,
    ">50K": 1
})

# Identify column types
numeric_cols = X.select_dtypes(include=np.number).columns
categorical_cols = X.select_dtypes(include="object").columns


# ==================================================
# 2. PREPROCESSING
# ==================================================

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train = preprocessor.fit_transform(X_train).toarray()
X_test = preprocessor.transform(X_test).toarray()

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
print("Training labels:", np.unique(y_train, return_counts=True))
print("Testing labels:", np.unique(y_test, return_counts=True))


# ==================================================
# 3. LOGISTIC REGRESSION
# ==================================================

our_model = LogisticRegression(
    C=1.0,
    solver="newton",
    max_newton_iter=100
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

our_accuracy = accuracy_score(y_test, our_pred)
sk_accuracy = accuracy_score(y_test, sk_pred)

print("\n========== LOGISTIC REGRESSION ==========")
print("Our Model Accuracy:", our_accuracy)
print("Sklearn Accuracy:", sk_accuracy)
print("Absolute Difference:", abs(our_accuracy - sk_accuracy))

print("\nOur Model Classification Report:")
print(classification_report(y_test, our_pred))


# ==================================================
# 4. SVM
# ==================================================

# Use a stratified sample to reduce kernel memory usage
X_svm, _, y_svm, _ = train_test_split(
    X_train,
    y_train,
    train_size=5000,
    random_state=42,
    stratify=y_train
)

# Our SVM
our_svm = SVC(
    C=1.0,
    kernel="rbf",
    gamma="scale",
    solver="smo",
    max_iter=100000
)

our_svm.fit(X_svm, y_svm)
our_svm_pred = our_svm.predict(X_test)

# Scikit-learn SVM
sk_svm = SKSVC(
    C=1.0,
    kernel="rbf",
    gamma="scale"
)

sk_svm.fit(X_svm, y_svm)
sk_svm_pred = sk_svm.predict(X_test)

our_svm_accuracy = accuracy_score(y_test, our_svm_pred)
sk_svm_accuracy = accuracy_score(y_test, sk_svm_pred)

print("\n========== SVM ==========")
print("SVM Training Samples:", len(y_svm))
print("Our SVM Accuracy:", our_svm_accuracy)
print("Sklearn SVM Accuracy:", sk_svm_accuracy)
print("Absolute Difference:", abs(our_svm_accuracy - sk_svm_accuracy))


# ==================================================
# 5. DECISION TREE
# ==================================================

our_tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=10
)

our_tree.fit(X_train, y_train)
our_tree_pred = our_tree.predict(X_test)

sk_tree = SKDecisionTree(
    criterion="gini",
    max_depth=10,
    random_state=42
)

sk_tree.fit(X_train, y_train)
sk_tree_pred = sk_tree.predict(X_test)

our_tree_accuracy = accuracy_score(y_test, our_tree_pred)
sk_tree_accuracy = accuracy_score(y_test, sk_tree_pred)

print("\n========== DECISION TREE ==========")
print("Our Tree Accuracy:", our_tree_accuracy)
print("Sklearn Tree Accuracy:", sk_tree_accuracy)
print("Absolute Difference:", abs(our_tree_accuracy - sk_tree_accuracy))


# ==================================================
# 6. FINAL SUMMARY
# ==================================================

print("\n========== FINAL ADULT INCOME RESULTS ==========")

print("\nLogistic Regression:")
print("Our Model:", round(our_accuracy * 100, 2), "%")
print("Sklearn:", round(sk_accuracy * 100, 2), "%")

print("\nSVM:")
print("Our Model:", round(our_svm_accuracy * 100, 2), "%")
print("Sklearn:", round(sk_svm_accuracy * 100, 2), "%")

print("\nDecision Tree:")
print("Our Model:", round(our_tree_accuracy * 100, 2), "%")
print("Sklearn:", round(sk_tree_accuracy * 100, 2), "%")


# ==========================================
# 7. LOGISTIC REGRESSION - SGD AND ADAM
# ==========================================

for solver in ["sgd", "adam"]:

    our_model = LogisticRegression(
        C=1.0,
        solver=solver,
        lr=0.01,
        n_iter=5000,
        batch_size=256,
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

our_svm_qp.fit(X_svm, y_svm)
our_qp_pred = our_svm_qp.predict(X_test)

sk_svm_qp = SKSVC(
    C=1.0,
    kernel="rbf",
    gamma="scale"
)

sk_svm_qp.fit(X_svm, y_svm)
sk_qp_pred = sk_svm_qp.predict(X_test)

our_qp_acc = accuracy_score(y_test, our_qp_pred)
sk_qp_acc = accuracy_score(y_test, sk_qp_pred)

print("\n========== SVM (QP) ==========")
print("Training Samples:", len(y_svm))
print("Our QP Accuracy:", our_qp_acc)
print("Sklearn Accuracy:", sk_qp_acc)
print("Absolute Difference:", abs(our_qp_acc - sk_qp_acc))


# ==========================================
# 9. DECISION TREE - ENTROPY
# ==========================================

our_entropy_tree = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=10
)

our_entropy_tree.fit(X_train, y_train)
our_entropy_pred = our_entropy_tree.predict(X_test)

sk_entropy_tree = SKDecisionTree(
    criterion="entropy",
    max_depth=10,
    random_state=42
)

sk_entropy_tree.fit(X_train, y_train)
sk_entropy_pred = sk_entropy_tree.predict(X_test)

our_entropy_acc = accuracy_score(y_test, our_entropy_pred)
sk_entropy_acc = accuracy_score(y_test, sk_entropy_pred)

print("\n========== DECISION TREE (ENTROPY) ==========")
print("Our Accuracy:", our_entropy_acc)
print("Sklearn Accuracy:", sk_entropy_acc)
print("Absolute Difference:", abs(our_entropy_acc - sk_entropy_acc))


# ==========================================
# ADULT INCOME - VISUALIZATION DASHBOARD
# ==========================================

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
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

models = {
    "Logistic Regression": (our_pred, sk_pred),
    "SVM (SMO)": (our_svm_pred, sk_svm_pred),
    "SVM (QP)": (our_qp_pred, sk_qp_pred),
    "Decision Tree (Gini)": (our_tree_pred, sk_tree_pred),
    "Decision Tree (Entropy)": (
        our_entropy_pred,
        sk_entropy_pred
    )
}

model_names = list(models.keys())

custom_accuracy = [
    accuracy_score(y_test, models[name][0]) * 100
    for name in model_names
]

reference_accuracy = [
    accuracy_score(y_test, models[name][1]) * 100
    for name in model_names
]

# ------------------------------------------
# 2. Select Decision Tree Entropy predictions
# ------------------------------------------

custom_best_pred = our_entropy_pred
reference_best_pred = sk_entropy_pred

# Calculate classification metrics
custom_metrics = [
    precision_score(y_test, custom_best_pred, zero_division=0),
    recall_score(y_test, custom_best_pred, zero_division=0),
    f1_score(y_test, custom_best_pred, zero_division=0)
]

reference_metrics = [
    precision_score(y_test, reference_best_pred, zero_division=0),
    recall_score(y_test, reference_best_pred, zero_division=0),
    f1_score(y_test, reference_best_pred, zero_division=0)
]

# ------------------------------------------
# 3. Create dashboard
# ------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(16, 11))

fig.suptitle(
    "ADULT INCOME CLASSIFICATION - MODEL DASHBOARD",
    fontsize=17,
    fontweight="bold"
)

# ------------------------------------------
# GRAPH 1: Accuracy comparison
# ------------------------------------------

ax = axes[0, 0]

x = np.arange(len(model_names))
width = 0.35

ax.bar(
    x - width / 2,
    custom_accuracy,
    width,
    label="Custom Implementation"
)

ax.bar(
    x + width / 2,
    reference_accuracy,
    width,
    label="Scikit-learn"
)

ax.set_title("Model Accuracy Comparison")
ax.set_ylabel("Accuracy (%)")
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=25, ha="right")
ax.set_ylim(0, 105)
ax.legend()
ax.grid(axis="y", alpha=0.3)

# ------------------------------------------
# GRAPH 2: Custom confusion matrix
# ------------------------------------------

ax = axes[0, 1]

cm_custom = confusion_matrix(
    y_test,
    custom_best_pred
)

sns.heatmap(
    cm_custom,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    ax=ax
)

ax.set_title("Custom Decision Tree - Entropy")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

# ------------------------------------------
# GRAPH 3: Reference confusion matrix
# ------------------------------------------

ax = axes[1, 0]

cm_reference = confusion_matrix(
    y_test,
    reference_best_pred
)

sns.heatmap(
    cm_reference,
    annot=True,
    fmt="d",
    cmap="Greens",
    cbar=False,
    ax=ax
)

ax.set_title("Scikit-learn Decision Tree - Entropy")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

# ------------------------------------------
# GRAPH 4: Classification metrics
# ------------------------------------------

ax = axes[1, 1]

metric_names = ["Precision", "Recall", "F1-score"]

x = np.arange(len(metric_names))
width = 0.35

ax.bar(
    x - width / 2,
    custom_metrics,
    width,
    label="Custom"
)

ax.bar(
    x + width / 2,
    reference_metrics,
    width,
    label="Scikit-learn"
)

ax.set_title("Decision Tree - Classification Metrics")
ax.set_ylabel("Score")
ax.set_xticks(x)
ax.set_xticklabels(metric_names)
ax.set_ylim(0, 1.1)
ax.legend()
ax.grid(axis="y", alpha=0.3)

# ------------------------------------------
# Save dashboard
# ------------------------------------------

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig(
    "results/adult_income_dashboard.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nAdult Income dashboard generated successfully!")
print("Saved at: results/adult_income_dashboard.png")
