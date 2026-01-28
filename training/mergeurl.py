import pandas as pd

# Load datasets safely
df1 = pd.read_csv(
    "datasets/url3.csv",
    encoding="latin-1",
    low_memory=False,
    on_bad_lines="skip"
)

df2 = pd.read_csv("datasets/url.csv")
df3 = pd.read_csv("datasets/url2.csv")

print("Loaded datasets:")
print("df1:", df1.shape)
print("df2:", df2.shape)
print("df3:", df3.shape)

# Keep only required columns
df1 = df1[["url", "label"]]
df2 = df2[["url", "label"]]
df3 = df3[["url", "label"]]

# Force correct data types
for df in [df1, df2, df3]:
    df["url"] = df["url"].astype(str)
    df["label"] = df["label"].astype(int)

# Merge all datasets
merged = pd.concat([df1, df2, df3], ignore_index=True)

# Remove duplicates
merged = merged.drop_duplicates()

# Remove missing values
merged = merged.dropna()

print("\nFinal merged dataset:")
print("Shape:", merged.shape)
print("Label distribution:")
print(merged["label"].value_counts())

# Save final dataset
merged.to_csv("datasets/url_final.csv", index=False)

print("\n✅ Final dataset saved as datasets/url_final.csv")
