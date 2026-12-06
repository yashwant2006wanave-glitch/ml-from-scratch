import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge as SKRidge
from sklearn.linear_model import Lasso as SKLasso
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

from mlscratch.numpy_ml.linear_models import Ridge, Lasso


# ---------------------------------------------------------
# 1. Load California Housing dataset
# ---------------------------------------------------------
print("Loading California Housing Dataset...")

data = fetch_california_housing()
X = data.data
y = data.target

print("Dataset Shape:", X.shape)
print("Target Shape:", y.shape)


# ---------------------------------------------------------
# 2. Split dataset
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ---------------------------------------------------------
# 3. Scale features
# ---------------------------------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


# ---------------------------------------------------------
# 4. Train models
# ---------------------------------------------------------
print("\n========== LINEAR REGRESSION BASELINE ==========")

linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

print("\n========== RIDGE REGRESSION ==========")

our_ridge = Ridge(alpha=1.0, solver="closed")
our_ridge.fit(X_train, y_train)

sk_ridge = SKRidge(alpha=1.0)
sk_ridge.fit(X_train, y_train)

print("\n========== LASSO REGRESSION ==========")

our_lasso = Lasso(alpha=0.01, max_iter=10000)
our_lasso.fit(X_train, y_train)

sk_lasso = SKLasso(alpha=0.01, max_iter=10000)
sk_lasso.fit(X_train, y_train)


# ---------------------------------------------------------
# 5. Predictions and evaluation
# ---------------------------------------------------------
models = {
    "Linear Regression": linear_model,
    "Custom Ridge": our_ridge,
    "Sklearn Ridge": sk_ridge,
    "Custom Lasso": our_lasso,
    "Sklearn Lasso": sk_lasso,
}

predictions = {}
results = {}

for name, model in models.items():
    y_pred = np.asarray(model.predict(X_test)).reshape(-1)

    predictions[name] = y_pred

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    results[name] = {
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    }

    print(f"\n{name}")
    print("MSE:", round(mse, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))


# ---------------------------------------------------------
# 6. Create results folder and save metrics
# ---------------------------------------------------------
os.makedirs("results", exist_ok=True)

results_df = pd.DataFrame(results).T
results_df.to_csv("results/california_housing_metrics.csv")

with open("results/california_housing_results.txt", "w", encoding="utf-8") as file:
    file.write("California Housing Regression Results\n")
    file.write("=" * 45 + "\n")
    file.write(f"Dataset shape: {X.shape}\n")
    file.write(f"Training samples: {X_train.shape[0]}\n")
    file.write(f"Testing samples: {X_test.shape[0]}\n\n")
    file.write(results_df.to_string(float_format=lambda value: f"{value:.4f}"))

print("\nMetrics saved to results/california_housing_metrics.csv")
print("Text results saved to results/california_housing_results.txt")


# ---------------------------------------------------------
# 7. Regression dashboard (2 rows x 3 columns)
# ---------------------------------------------------------
plt.style.use("default")
fig, axes = plt.subplots(2, 3, figsize=(19, 11))
fig.suptitle(
    "California Housing — Regression Performance Dashboard",
    fontsize=18,
    fontweight="bold"
)

# Plot 1: Actual vs predicted values for all models
ax = axes[0, 0]
sample_size = min(1000, len(y_test))
sample_indices = np.linspace(0, len(y_test) - 1, sample_size, dtype=int)

ax.scatter(
    y_test[sample_indices],
    predictions["Linear Regression"][sample_indices],
    alpha=0.35,
    s=13,
    label="Linear Regression"
)
ax.scatter(
    y_test[sample_indices],
    predictions["Custom Ridge"][sample_indices],
    alpha=0.35,
    s=13,
    label="Custom Ridge"
)
ax.scatter(
    y_test[sample_indices],
    predictions["Custom Lasso"][sample_indices],
    alpha=0.35,
    s=13,
    label="Custom Lasso"
)

plot_min = min(y_test.min(), min(prediction.min() for prediction in predictions.values()))
plot_max = max(y_test.max(), max(prediction.max() for prediction in predictions.values()))
ax.plot([plot_min, plot_max], [plot_min, plot_max], "k--", linewidth=1.5, label="Ideal prediction")
ax.set_title("Actual vs Predicted Values")
ax.set_xlabel("Actual house value ($100,000s)")
ax.set_ylabel("Predicted house value ($100,000s)")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)


# Plot 2: Residual distribution for selected models
ax = axes[0, 1]
for name in ["Linear Regression", "Custom Ridge", "Custom Lasso"]:
    residuals = y_test - predictions[name]
    ax.hist(residuals, bins=45, alpha=0.45, label=name)
ax.axvline(0, color="black", linestyle="--", linewidth=1)
ax.set_title("Residual Distribution")
ax.set_xlabel("Residual (actual - predicted)")
ax.set_ylabel("Frequency")
ax.legend(fontsize=8)
ax.grid(alpha=0.2)


# Plot 3: Residuals vs predicted values
ax = axes[0, 2]
for name in ["Linear Regression", "Custom Ridge", "Custom Lasso"]:
    residuals = y_test - predictions[name]
    ax.scatter(
        predictions[name],
        residuals,
        alpha=0.25,
        s=10,
        label=name
    )
ax.axhline(0, color="black", linestyle="--", linewidth=1.3)
ax.set_title("Residuals vs Predicted Values")
ax.set_xlabel("Predicted house value ($100,000s)")
ax.set_ylabel("Residual")
ax.legend(fontsize=8)
ax.grid(alpha=0.2)


# Plot 4: MSE comparison
ax = axes[1, 0]
names = list(results.keys())
mse_values = [results[name]["MSE"] for name in names]
bars = ax.bar(names, mse_values)
ax.set_title("Mean Squared Error (MSE)")
ax.set_ylabel("MSE (lower is better)")
ax.tick_params(axis="x", rotation=35, labelsize=8)
ax.grid(axis="y", alpha=0.25)
for bar, value in zip(bars, mse_values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.3f}",
        ha="center",
        va="bottom",
        fontsize=8
    )


# Plot 5: RMSE comparison
ax = axes[1, 1]
rmse_values = [results[name]["RMSE"] for name in names]
bars = ax.bar(names, rmse_values)
ax.set_title("Root Mean Squared Error (RMSE)")
ax.set_ylabel("RMSE (lower is better)")
ax.tick_params(axis="x", rotation=35, labelsize=8)
ax.grid(axis="y", alpha=0.25)
for bar, value in zip(bars, rmse_values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.3f}",
        ha="center",
        va="bottom",
        fontsize=8
    )


# Plot 6: R2 comparison
ax = axes[1, 2]
r2_values = [results[name]["R2"] for name in names]
bars = ax.bar(names, r2_values)
ax.set_title("R² Score Comparison")
ax.set_ylabel("R² (higher is better)")
ax.tick_params(axis="x", rotation=35, labelsize=8)
ax.grid(axis="y", alpha=0.25)
for bar, value in zip(bars, r2_values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.3f}",
        ha="center",
        va="bottom",
        fontsize=8
    )

plt.tight_layout(rect=[0, 0, 1, 0.95])

dashboard_path = "results/california_housing_dashboard.png"
plt.savefig(dashboard_path, dpi=300, bbox_inches="tight")
print(f"\nDashboard saved to {dashboard_path}")

plt.show()

print("\nCalifornia Housing regression experiment and dashboard completed!")
