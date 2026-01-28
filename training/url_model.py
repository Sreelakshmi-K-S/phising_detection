import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load dataset safely
data = pd.read_csv(
    "datasets/url3.csv",
    encoding="latin-1",
    low_memory=False,
    on_bad_lines="skip"
)

print("Dataset loaded successfully")
print("Initial shape:", data.shape)

# 2. Keep only required columns
data = data[["url", "label"]]

# 3. Clean datatypes
data["url"] = data["url"].astype(str)
data["label"] = data["label"].astype(int)

# 4. Drop missing / duplicate rows
data = data.dropna()
data = data.drop_duplicates()

print("After cleaning:")
print(data["label"].value_counts())

# 🔥 IMPORTANT: SAMPLE DATA (do NOT skip this)
data = data.sample(n=300000, random_state=42)
print("After sampling:", data.shape)

# 5. Define X and y
X_text = data["url"]
y = data["label"]

# 6. Train-test split BEFORE vectorization (CRITICAL FIX)
X_text_train, X_text_test, y_train, y_test = train_test_split(
    X_text,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 7. Vectorization (character-level for URLs)
vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=10,
    max_df=0.95,
    max_features=50000,
    sublinear_tf=True
)

# Fit ONLY on training data
X_train = vectorizer.fit_transform(X_text_train)

# Transform test data
X_test = vectorizer.transform(X_text_test)

# 8. Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 9. Evaluate
accuracy = accuracy_score(y_test, model.predict(X_test))
print("✅ URL Model Accuracy:", round(accuracy, 4))

# 10. Save model + vectorizer
joblib.dump(model, "models/url_model.pkl")
joblib.dump(vectorizer, "models/url_vectorizer.pkl")

print("✅ URL model and vectorizer saved successfully!")
