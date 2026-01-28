import joblib
import string
import re

# ================= LOAD MODELS =================

message_model = joblib.load("models/message_model.pkl")
message_vectorizer = joblib.load("models/vectorizer.pkl")

url_model = joblib.load("models/url_model.pkl")
url_vectorizer = joblib.load("models/url_vectorizer.pkl")

# ================= RULE-BASED CONSTANTS =================

SAFE_DOMAINS = [
    "google.com", "paypal.com", "amazon.com", "amazon.in",
    "sbi.co.in", "icicibank.com", "hdfcbank.com",
    "microsoft.com", "apple.com", "github.com"
]

PHISHING_KEYWORDS = [
    "secure", "login", "verify", "update", "free",
    "gift", "kyc", "account", "bank", "confirm",
    "alert", "suspend", "blocked"
]


COMMON_BRANDS = ["amazon", "paypal", "google", "facebook", "sbi"]

# ================= HELPER FUNCTIONS =================

def is_url(text):
    return bool(re.search(
        r"(http[s]?://|www\.|[a-zA-Z0-9-]+\.[a-zA-Z]{2,})",
        text.lower()
    ))

def is_known_safe_domain(url):
    return any(domain in url.lower() for domain in SAFE_DOMAINS)

def has_phishing_keywords(url):
    return any(word in url.lower() for word in PHISHING_KEYWORDS)

def is_typo_domain(url):
    return any(
        brand in url.lower() and brand + "." not in url.lower()
        for brand in COMMON_BRANDS
    )

def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

def calibrate_risk(prob):
    return round(min(95, max(5, prob * 100)), 2)

# ================= MAIN DETECTOR =================

print("\n--- Phishing Detection System ---")

while True:
    user_input = input("\nEnter message or URL (or exit): ").strip()

    if user_input.lower() == "exit":
        print("Exiting...")
        break

    # ================= URL DETECTION =================
    if is_url(user_input):
        print("🔗 Input Type: URL")

        # 1️⃣ Whitelisted domains → SAFE
        if is_known_safe_domain(user_input):
            print("✅ Result: SAFE")
            print("📊 Risk Score: 5.0%")
            continue

        # 2️⃣ Obvious phishing rules → PHISHING
        if has_phishing_keywords(user_input) or is_typo_domain(user_input):
            print("⚠️ Result: PHISHING / MALICIOUS")
            print("📊 Risk Score: 90.0%")
            continue

        # 3️⃣ ML-based prediction
        X = url_vectorizer.transform([user_input])
        prob = url_model.predict_proba(X)[0][1]
        prediction = int(prob >= 0.5)
        risk = calibrate_risk(prob)

    # ================= MESSAGE DETECTION =================
    else:
        print("💬 Input Type: Message")

        processed = preprocess_text(user_input)
        X = message_vectorizer.transform([processed])
        prob = message_model.predict_proba(X)[0][1]
        prediction = int(prob >= 0.5)
        risk = calibrate_risk(prob)

    # ================= RESULT =================
    if prediction == 1:
        print("⚠️ Result: PHISHING / MALICIOUS")
    else:
        print("✅ Result: SAFE")

    print(f"📊 Risk Score: {risk}%")
