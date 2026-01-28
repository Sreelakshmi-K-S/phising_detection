import joblib
import string

# Load saved model
model = joblib.load("message_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def preprocess_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

print("\n--- Phishing Detection System ---")

while True:
    user_input = input("\nEnter a message (or exit): ")

    if user_input.lower() == "exit":
        break

    processed = preprocess_text(user_input)
    vector_input = vectorizer.transform([processed])

    prediction = model.predict(vector_input)[0]
    probability = model.predict_proba(vector_input)[0][1]
    risk_score = round(probability * 100, 2)

    if prediction == 1:
        print("⚠️ Phishing Message Detected")
    else:
        print("✅ Legitimate Message")

    print("Risk Score:", risk_score, "%")
