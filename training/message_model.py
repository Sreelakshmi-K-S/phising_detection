import pandas as pd
import string
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load CLEAN dataset
data = pd.read_csv("datasets/merge.csv")

# 2. Preprocessing function
def preprocess_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

data["text"] = data["text"].apply(preprocess_text)

# 3. Define X (text) and y (labels)  ✅ FIX
X_text = data["text"]
y = data["label"]

# 4. Feature extraction (TF-IDF with bigrams)
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2
)

X = vectorizer.fit_transform(X_text)   # ✅ THIS WAS MISSING

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Train model (better than Naive Bayes)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 7. Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Message Model Accuracy:", accuracy)

# 8. Save model and vectorizer
joblib.dump(model, "models/message_model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("✅ Message model and vectorizer saved successfully!")
