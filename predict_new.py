"""
predict_new.py
- Load saved model and vectorizer
- Classify a new SMS message as spam or ham
"""

import joblib
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.preprocessing import preprocess_text


def predict_sms(message, model_path="models/linear_svm.pkl",
                vectorizer_path="models/tfidf_vectorizer.pkl"):
    """Classify a single SMS message."""

    # Load model and vectorizer
    if not os.path.exists(model_path):
        print(f"❌ Model not found at '{model_path}'")
        print("   Run 'python main.py' first to train models.")
        return None

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    # Preprocess
    clean_msg = preprocess_text(message)

    # Transform
    msg_vec = vectorizer.transform([clean_msg])

    # Predict
    prediction = model.predict(msg_vec)[0]
    label = "SPAM" if prediction == 1 else "HAM (Legitimate)"

    # Probability
    prob = None
    if hasattr(model, 'predict_proba'):
        prob = model.predict_proba(msg_vec)[0]
        spam_prob = prob[1]
    else:
        spam_prob = None

    # Print result
    print(f"\n{'='*50}")
    print(f"📱 SMS SPAM DETECTION RESULT")
    print(f"{'='*50}")
    print(f"   Message: \"{message}\"")
    print(f"   Cleaned: \"{clean_msg}\"")
    print(f"   Result:  {'🔴' if prediction==1 else '🟢'} {label}")

    if spam_prob is not None:
        print(f"   Confidence:")
        print(f"      Ham:  {prob[0]*100:.1f}%")
        print(f"      Spam: {spam_prob*100:.1f}%")

        if spam_prob > 0.8:
            print(f"   ⚠️  HIGH SPAM RISK - Block this message!")
        elif spam_prob > 0.5:
            print(f"   ⚡ SUSPICIOUS - Send to spam folder.")
        else:
            print(f"   ✅ SAFE - Message appears legitimate.")

    print(f"{'='*50}\n")

    return prediction, spam_prob


def interactive_mode():
    """Run in interactive mode - type messages to classify."""
    print("""
    ╔══════════════════════════════════════════════╗
    ║   📱 SMS Spam Detector - Interactive Mode    ║
    ║   Type a message and press Enter to classify ║
    ║   Type 'quit' to exit                        ║
    ╚══════════════════════════════════════════════╝
    """)

    while True:
        message = input("📲 Enter SMS message: ").strip()

        if message.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break

        if not message:
            print("   ⚠️ Please enter a message.")
            continue

        predict_sms(message)


if __name__ == "__main__":
    # Demo predictions
    print("🔍 Demo Predictions:\n")

    test_messages = [
        "Congratulations! You've been selected for a free iPhone! Click here now!",
        "Hey mom, I'll be home late tonight. Don't wait for me for dinner.",
        "WINNER!! You have been selected to receive a cash prize of $5000!",
        "Are you still coming to the meeting at 3pm?",
    ]

    for msg in test_messages:
        predict_sms(msg)

    # Uncomment below to run in interactive mode:
    # interactive_mode()