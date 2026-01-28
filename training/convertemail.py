import pandas as pd

# Load Enron dataset
df = pd.read_csv("datasets/raw_email.csv")

# Rename column
df = df.rename(columns={"text_combined": "text"})

# Force ALL labels to 0 (legitimate)
df["label"] = 0

df = df[["label", "text"]]
df = df.dropna()
df = df.drop_duplicates()

print("\n🟢EMAILS (LEGITIMATE)")
print(df["label"].value_counts())

df.to_csv("datasets/email.csv", index=False)
print("\n✅ Email dataset cleaned and saved")
