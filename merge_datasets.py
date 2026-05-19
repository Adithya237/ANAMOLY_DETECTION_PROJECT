import pandas as pd

# ---------- LOAD ----------
df1 = pd.read_csv("output/data_log.csv")

df2 = pd.read_csv("datasets/merged/har_features.csv")

df3 = pd.read_csv("datasets/merged/urfall_features.csv")

df4 = pd.read_csv("datasets/merged/le2i_features.csv")

# ---------- COMBINE ----------
merged = pd.concat([
    df1,
    df2,
    df3,
    df4
])

# ---------- REMOVE BAD ROWS ----------
merged = merged.dropna()

# ---------- KEEP REQUIRED COLUMNS ----------
columns_needed = [
    "score",
    "aspect",
    "center_y",
    "label"
]

merged = merged[columns_needed]

# ---------- SAVE ----------
merged.to_csv(
    "datasets/merged/final_dataset.csv",
    index=False
)

print("\nFinal dataset created successfully")

print("\nDataset Shape:")
print(merged.shape)

print("\nLabel Distribution:")
print(merged["label"].value_counts())