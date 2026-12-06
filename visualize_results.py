
import os
import matplotlib.pyplot as plt
import numpy as np

# Output folder
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Common function for classification graphs
def plot_accuracy(dataset, models, custom, reference, filename, note=""):

    x = np.arange(len(models))
    width = 0.35

    plt.figure(figsize=(12, 6))

    plt.bar(
        x - width / 2,
        custom,
        width,
        label="Custom Implementation"
    )

    plt.bar(
        x + width / 2,
        reference,
        width,
        label="Reference Implementation"
    )

    plt.title(f"{dataset} - Accuracy Comparison")
    plt.xlabel("Models")
    plt.ylabel("Accuracy (%)")

    plt.xticks(x, models, rotation=20, ha="right")
    plt.ylim(0, 105)

    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    if note:
        plt.figtext(0.5, 0.01, note, ha="center")

    plt.tight_layout(rect=[0, 0.05, 1, 1])

    plt.savefig(
        os.path.join(RESULTS_DIR, filename),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()
    print(f"Saved: {filename}")


# 1. HEART DISEASE
plot_accuracy(
    "Heart Disease",
    [
        "LR Newton", "LR SGD", "LR Adam",
        "SVM SMO", "SVM QP",
        "Tree Gini", "Tree Entropy", "FFN"
    ],
    [80.98, 80.98, 80.98, 92.68, 92.68, 87.32, 86.83, 92.68],
    [80.98, 80.98, 80.98, 92.68, 92.68, 87.32, 86.83, 93.17],
    "heart_disease_accuracy.png",
    "820 training / 205 testing samples"
)


# 2. ADULT INCOME
plot_accuracy(
    "Adult Income",
    [
        "LR Newton", "LR SGD", "LR Adam",
        "SVM SMO", "SVM QP",
        "Tree Gini", "Tree Entropy"
    ],
    [85.43, 85.48, 85.44, 85.57, 85.57, 86.05, 86.21],
    [85.43, 85.43, 85.43, 85.57, 85.57, 86.06, 86.22],
    "adult_income_accuracy.png",
    "39,073 train / 9,769 test; SVM used 5,000 training samples"
)


# 3. FASHION MNIST
plot_accuracy(
    "Fashion-MNIST",
    [
        "FFN", "CNN", "LR OvR",
        "Tree Gini", "Tree Entropy",
        "SVM SMO", "SVM QP"
    ],
    [89.78, 91.69, 84.18, 76.17, 76.94, 79.54, 79.53],
    [88.36, 91.53, 83.96, 75.81, 76.92, 79.53, 79.53],
    "fashion_mnist_accuracy.png",
    "FFN/CNN: 60,000; LR/trees: 10,000; SVM: 1,000 training samples"
)


# 4. DIGITS
plot_accuracy(
    "Digits",
    [
        "Logistic Regression", "Tree Gini",
        "Tree Entropy", "SVM SMO",
        "SVM QP", "FFN", "CNN"
    ],
    [96.94, 83.06, 85.56, 97.22, 97.22, 97.22, 96.94],
    [96.94, 81.39, 86.11, 97.22, 97.22, 97.22, 96.11],
    "digits_accuracy.png",
    "1,437 training / 360 testing samples"
)


# 5. CALIFORNIA HOUSING REGRESSION
regression_models = [
    "Linear Regression\n(Sklearn)",
    "Ridge\n(Custom)",
    "Ridge\n(Sklearn)",
    "Lasso\n(Custom)",
    "Lasso\n(Sklearn)"
]

regression_metrics = {
    "MSE": [0.5559, 0.5559, 0.5559, 0.5482, 0.5483],
    "RMSE": [0.7456, 0.7456, 0.7456, 0.7404, 0.7404],
    "R2": [0.5758, 0.5758, 0.5758, 0.5816, 0.5816]
}


def plot_regression(metric, values):

    plt.figure(figsize=(10, 6))

    bars = plt.bar(regression_models, values)

    plt.title(f"California Housing - {metric} Comparison")
    plt.ylabel(metric)

    plt.grid(axis="y", alpha=0.3)

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.4f}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()

    filename = f"california_housing_{metric.lower()}.png"

    plt.savefig(
        os.path.join(RESULTS_DIR, filename),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()
    print(f"Saved: {filename}")


for metric, values in regression_metrics.items():
    plot_regression(metric, values)


print("\nAll 7 visualization graphs generated successfully!")
print(f"Check the '{RESULTS_DIR}' folder.")
