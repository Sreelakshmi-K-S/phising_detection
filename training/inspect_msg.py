import pandas as pd

data = pd.read_csv("datasets/data.csv")

# Show sample phishing messages
print("🔴 Sample PHISHING messages:\n")
print(data[data["label"] == 1]["text"].sample(10, random_state=42))

print("\n🟢 Sample SAFE messages:\n")
print(data[data["label"] == 0]["text"].sample(10, random_state=42))