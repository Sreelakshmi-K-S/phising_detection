from flask import Flask, render_template, request
import joblib
import string
import re

app = Flask(__name__)

# Load models
message_model = joblib.load("models/message_model.pkl")
message_vectorizer = joblib.load("models/vectorizer.pkl")
url_model = joblib.load("models/url_model.pkl")
url_vectorizer = joblib.load("models/url_vectorizer.pkl")

SAFE_DOMAINS = [
    "google.com", "paypal.com", "amazon.com", "amazon.in",
    "sbi.co.in", "icicibank.com", "hdfcbank.com",
    "microsoft.com", "apple.com", "github.com"
]

PHISHING_KEYWORDS = [
    "secure", "login", "verify", "update", "free",
    "gift", "kyc", "account", "bank", "confirm"
]

def is_url(text):
    return bool(re.search(r"(http[s]?://|www\.|[a-zA-Z0-9-]+\.[a-zA-Z]{2,})", text.lower()))

def is_known_safe_domain(url):
    return any(domain in url.lower() for domain in SAFE_DOMAINS)

def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

def calibrate_risk(prob):
    return round(min(95, max(5, prob * 100)), 2)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    risk = None
    input_type = None

    if request.method == "POST":
        user_input = request.form["user_input"]

        if is_url(user_input):
            input_type = "URL"

            if is_known_safe_domain(user_input):
                result = "SAFE"
                risk = 5
            else:
                X = url_vectorizer.transform([user_input])
                prob = url_model.predict_proba(X)[0][1]
                result = "PHISHING" if prob >= 0.5 else "SAFE"
                risk = calibrate_risk(prob)

        else:
            input_type = "Message"
            processed = preprocess_text(user_input)
            X = message_vectorizer.transform([processed])
            prob = message_model.predict_proba(X)[0][1]
            result = "PHISHING" if prob >= 0.5 else "SAFE"
            risk = calibrate_risk(prob)

    return render_template("index.html", result=result, risk=risk, input_type=input_type)

if __name__ == "__main__":
    app.run(debug=True)
