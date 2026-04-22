"""
main.py
=======
Spam SMS Detection - Main Entry Point

Complete pipeline:
1. Load & explore data
2. Preprocess text
3. Extract features (TF-IDF)
4. Train models (Naive Bayes, Logistic Regression, SVM)
5. Evaluate models
6. Generate visualizations
7. Save results
8. Demo predictions

Usage:
    python main.py
"""

import os
import sys
import time
import warnings
import pandas as pd

warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_data, explore_data
from src.preprocessing import preprocess_pipeline
from src.feature_extraction import feature_extraction_pipeline
from src.models import train_all_models, predict, predict_probability
from src.evaluation import evaluate_all_models, print_comparison
from src.visualize import run_all_visualizations


def main():
    """Main function to run the spam detection pipeline."""

    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║          📱 SPAM SMS DETECTION SYSTEM 📱                ║
    ║                                                          ║
    ║   Classifying SMS messages as Spam or Legitimate         ║
    ║   Techniques: TF-IDF, Word Embeddings                   ║
    ║   Models: Naive Bayes, Logistic Regression, SVM         ║
    ╚══════════════════════════════════════════════════════════╝
    """)

    total_start = time.time()

    # ============================================================
    # STEP 1: Load Data
    # ============================================================
    print("\n" + "▶" * 60)
    print("STEP 1: LOADING DATA")
    print("▶" * 60)

    df = load_data("data/spam.csv")

    # ============================================================
    # STEP 2: Explore Data
    # ============================================================
    print("\n" + "▶" * 60)
    print("STEP 2: EXPLORING DATA")
    print("▶" * 60)

    label_counts = explore_data(df)

    # ============================================================
    # STEP 3: Preprocess Text
    # ============================================================
    print("\n" + "▶" * 60)
    print("STEP 3: TEXT PREPROCESSING")
    print("▶" * 60)

    df_processed, X_train, X_test, y_train, y_test = preprocess_pipeline(df)

    # ============================================================
    # STEP 4: Feature Extraction
    # ============================================================
    print("\n" + "▶" * 60)
    print("STEP 4: FEATURE EXTRACTION")
    print("▶" * 60)

    # Options: 'tfidf', 'count', 'char_tfidf', 'combined'
    FEATURE_METHOD = 'tfidf'

    X_train_feat, X_test_feat, vectorizers, spam_terms, ham_terms = \
        feature_extraction_pipeline(X_train, X_test, y_train, method=FEATURE_METHOD)

    # ============================================================
    # STEP 5: Train Models
    # ============================================================
    print("\n" + "▶" * 60)
    print("STEP 5: TRAINING MODELS")
    print("▶" * 60)

    models = train_all_models(X_train_feat, y_train)

    # ============================================================
    # STEP 6: Evaluate Models
    # ============================================================
    print("\n" + "▶" * 60)
    print("STEP 6: EVALUATING MODELS")
    print("▶" * 60)

    comparison_df, cms, curves = evaluate_all_models(models, X_test_feat, y_test)
    comparison_df = print_comparison(comparison_df)

    # ============================================================
    # STEP 7: Visualizations
    # ============================================================
    print("\n" + "▶" * 60)
    print("STEP 7: GENERATING VISUALIZATIONS")
    print("▶" * 60)

    try:
        run_all_visualizations(
            df_processed, comparison_df, cms, curves,
            spam_terms, ham_terms
        )
    except Exception as e:
        print(f"⚠️ Visualization error (non-critical): {e}")
        print("   May happen in headless environments. Plots are optional.")

    # ============================================================
    # STEP 8: Save Results
    # ============================================================
    print("\n" + "▶" * 60)
    print("STEP 8: SAVING RESULTS")
    print("▶" * 60)

    os.makedirs("results", exist_ok=True)
    comparison_df.to_csv("results/model_comparison.csv")
    print("💾 Saved: results/model_comparison.csv")

    # Save test data for reference
    test_df = pd.DataFrame({
        'message': X_test.values,
        'actual_label': y_test.map({0: 'ham', 1: 'spam'}).values
    })
    test_df.to_csv("results/test_data.csv", index=False)
    print("💾 Saved: results/test_data.csv")

    # ============================================================
    # STEP 9: Demo Predictions
    # ============================================================
    print("\n" + "▶" * 60)
    print("STEP 9: DEMO - TESTING ON SAMPLE MESSAGES")
    print("▶" * 60)

    # Test on sample messages from the test set
    print("\n🔍 Testing on 5 random test messages:")
    print("-" * 60)

    sample_indices = X_test.sample(5, random_state=42).index

    for idx, actual_idx in enumerate(sample_indices):
        msg = X_test.loc[actual_idx]
        actual = y_test.loc[actual_idx]
        actual_label = "🔴 SPAM" if actual == 1 else "🟢 HAM"

        print(f"\n   📩 Sample {idx+1}:")
        print(f"      Message: \"{msg[:80]}{'...' if len(msg) > 80 else ''}\"")
        print(f"      Actual:  {actual_label}")

        for name, model in models.items():
            # Transform message using same vectorizer
            msg_vec = vectorizers[FEATURE_METHOD].transform([msg])
            pred = model.predict(msg_vec)[0]
            prob = predict_probability(model, msg_vec)
            prob_str = f" ({prob[0]*100:.1f}% spam)" if prob is not None else ""
            emoji = '🔴' if pred == 1 else '🟢'
            label = 'Spam' if pred == 1 else 'Ham'
            match = '✅' if pred == actual else '❌'
            print(f"      {name}: {emoji} {label}{prob_str} {match}")

    # Test on custom messages
    print("\n\n🔍 Testing on CUSTOM messages:")
    print("-" * 60)

    custom_messages = [
        "Congratulations! You've won a $1000 Walmart gift card. Go to http://bit.ly/claim now!",
        "Hey, are you coming to the party tonight?",
        "URGENT! Your account has been compromised. Call 0800-123-4567 immediately.",
        "Can you pick up some milk on your way home?",
        "FREE entry to our weekly lottery! Text WIN to 80888 to enter.",
        "I'll be there in 10 minutes, just left home.",
        "You have been selected for a cash prize! Call now to claim.",
        "Thanks for dinner last night, it was great seeing you!"
    ]

    for msg in custom_messages:
        print(f"\n   📩 \"{msg[:70]}{'...' if len(msg) > 70 else ''}\"")

        # Preprocess the message
        from src.preprocessing import preprocess_text
        clean_msg = preprocess_text(msg)

        # Transform
        msg_vec = vectorizers[FEATURE_METHOD].transform([clean_msg])

        for name, model in models.items():
            pred = model.predict(msg_vec)[0]
            prob = predict_probability(model, msg_vec)
            prob_str = f" ({prob[0]*100:.1f}% spam)" if prob is not None else ""
            emoji = '🔴' if pred == 1 else '🟢'
            label = 'Spam' if pred == 1 else 'Ham'
            print(f"      {name}: {emoji} {label}{prob_str}")

    # ============================================================
    # Summary
    # ============================================================
    total_time = time.time() - total_start

    print("\n" + "╔" + "═" * 58 + "╗")
    print("║" + " " * 58 + "║")
    print("║        ✅ PIPELINE COMPLETED SUCCESSFULLY ✅             ║")
    print(f"║        Total Time: {total_time:.1f} seconds"
          + " " * (58 - 28 - len(f"{total_time:.1f}")) + "║")
    print("║" + " " * 58 + "║")
    print("║   📁 Models saved to:  models/                          ║")
    print("║   📁 Plots saved to:   plots/                           ║")
    print("║   📁 Results saved to: results/                         ║")
    print("║" + " " * 58 + "║")
    print("╚" + "═" * 58 + "╝\n")


if __name__ == "__main__":
    main()