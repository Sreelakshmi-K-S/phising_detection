import pandas as pd

# 1. Load raw dataset (auto-detect separator)
data = pd.read_csv(
    "datasets/raw_data.csv",
    sep=None,
    engine="python",
    encoding="latin-1"
)

print("Detected columns:", list(data.columns))

# Take first two columns
data = data.iloc[:, :2]
data.columns = ["label", "text"]

# ---------------- BEFORE CLEANING ----------------
print("\n🔴 BEFORE CLEANING")
print("Total rows:", data.shape[0])
print("Label distribution:")
print(data["label"].value_counts())

# 2. Normalize labels
data["label"] = data["label"].str.lower().str.strip()
data["label"] = data["label"].map({
    "spam": 1,
    "ham": 0
})

# 3. STEP 1 Cleaning
data = data.dropna()
data = data.drop_duplicates()

# ---------------- AFTER CLEANING ----------------
print("\n🟢 AFTER CLEANING")
print("Total rows:", data.shape[0])
print("Label distribution:")
print(data["label"].value_counts())

# 4. Save cleaned dataset
data.to_csv("datasets/data.csv", index=False)

print("\n✅ STEP 1 COMPLETE: Clean dataset saved as data_clean.csv")
