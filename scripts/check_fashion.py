import pandas as pd
import numpy as np

# Load datasets
train_df = pd.read_csv("datasets/fashion-mnist/fashion-mnist_train.csv")
test_df = pd.read_csv("datasets/fashion-mnist/fashion-mnist_test.csv")

# Dataset dimensions
print("Training Dataset Shape:", train_df.shape)
print("Testing Dataset Shape:", test_df.shape)

# Check columns
print("\nFirst 10 Columns:")
print(train_df.columns[:10].tolist())

# Separate labels and pixels
X_train = train_df.drop(columns=["label"]).values
y_train = train_df["label"].values

X_test = test_df.drop(columns=["label"]).values
y_test = test_df["label"].values

# Check image dimensions
print("\nTraining Images:", X_train.shape)
print("Testing Images:", X_test.shape)

# Check labels
print("\nTraining Label Distribution:")
print(np.unique(y_train, return_counts=True))

print("\nTesting Label Distribution:")
print(np.unique(y_test, return_counts=True))

# Pixel range
print("\nMinimum Pixel Value:", X_train.min())
print("Maximum Pixel Value:", X_train.max())

# Missing values
print("\nMissing Values:", train_df.isnull().sum().sum())