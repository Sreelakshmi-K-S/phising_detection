import pandas as pd

# Load cleaned datasets
sms_df = pd.read_csv("datasets/data.csv")
enron_df = pd.read_csv("datasets/email.csv")

# Merge
merged_df = pd.concat([sms_df, enron_df], ignore_index=True)

# Final clean
merged_df = merged_df.dropna()
merged_df = merged_df.drop_duplicates()

print("\n📊 FINAL MERGED DATASET")

print("Total rows:", merged_df.shape[0])
print("Label distribution:")
print(merged_df["label"].value_counts())

# Save final dataset
merged_df.to_csv("datasets/merge.csv", index=False)

print("\n✅ DATASETS MERGED SUCCESSFULLY")
