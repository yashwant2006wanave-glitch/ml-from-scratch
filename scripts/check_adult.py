import pandas as pd

df = pd.read_csv("datasets/adult.csv")

print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTarget Distribution:")
print(df.iloc[:, -1].value_counts())

print("\n '?' Values in Each Column:")

for col in df.select_dtypes(include="object").columns:
    count = (df[col] == "?").sum()
    if count > 0:
        print(col, ":", count)

# Replace '?' with 'Unknown'
df = df.replace("?", "Unknown")

print("\nMissing values after cleaning:")
for col in df.select_dtypes(include="object").columns:
    print(col, ":", (df[col] == "?").sum())

print("\nDataset shape after cleaning:", df.shape)
