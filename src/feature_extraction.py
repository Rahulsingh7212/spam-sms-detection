"""
feature_extraction.py
- TF-IDF vectorization (unigrams, bigrams)
- Word count features
- Character length features
- Saves vectorizers for future use
"""

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from scipy.sparse import hstack, csr_matrix
import numpy as np
import joblib
import os


def create_tfidf_features(X_train, X_test, max_features=5000, ngram_range=(1, 2)):
    """
    Create TF-IDF features from text data.
    Uses unigrams and bigrams by default.
    """
    print("\n   📊 Creating TF-IDF features...")
    print(f"      max_features={max_features}, ngram_range={ngram_range}")

    tfidf = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=2,          # Ignore terms in less than 2 documents
        max_df=0.95,       # Ignore terms in more than 95% of documents
        sublinear_tf=True  # Apply sublinear tf scaling (1 + log(tf))
    )

    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    print(f"      TF-IDF matrix shape: Train={X_train_tfidf.shape}, Test={X_test_tfidf.shape}")
    print(f"      Vocabulary size: {len(tfidf.vocabulary_)}")

    # Save vectorizer
    os.makedirs("models", exist_ok=True)
    joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")
    print("      💾 Saved: models/tfidf_vectorizer.pkl")

    return X_train_tfidf, X_test_tfidf, tfidf


def create_count_features(X_train, X_test, max_features=3000):
    """Create count-based features (Bag of Words)."""
    print("\n   📊 Creating Count (BoW) features...")

    count_vec = CountVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )

    X_train_count = count_vec.fit_transform(X_train)
    X_test_count = count_vec.transform(X_test)

    print(f"      Count matrix shape: Train={X_train_count.shape}, Test={X_test_count.shape}")

    joblib.dump(count_vec, "models/count_vectorizer.pkl")
    print("      💾 Saved: models/count_vectorizer.pkl")

    return X_train_count, X_test_count, count_vec


def create_character_tfidf_features(X_train, X_test, max_features=3000):
    """Create character-level TF-IDF features (catches word patterns)."""
    print("\n   📊 Creating Character-level TF-IDF features...")

    char_tfidf = TfidfVectorizer(
        analyzer='char_wb',
        ngram_range=(3, 5),
        max_features=max_features,
        sublinear_tf=True
    )

    X_train_char = char_tfidf.fit_transform(X_train)
    X_test_char = char_tfidf.transform(X_test)

    print(f"      Char TF-IDF shape: Train={X_train_char.shape}, Test={X_test_char.shape}")

    joblib.dump(char_tfidf, "models/char_tfidf_vectorizer.pkl")
    print("      💾 Saved: models/char_tfidf_vectorizer.pkl")

    return X_train_char, X_test_char, char_tfidf


def get_top_tfidf_terms(tfidf, y_train, X_train_tfidf, top_n=20):
    """Get top TF-IDF terms that distinguish spam from ham."""
    print("\n   📊 Top TF-IDF terms by class:")

    feature_names = np.array(tfidf.get_feature_names_out())

    # Spam terms
    spam_mask = (y_train == 1).values
    ham_mask = (y_train == 0).values

    spam_mean = np.asarray(X_train_tfidf[spam_mask].mean(axis=0)).flatten()
    ham_mean = np.asarray(X_train_tfidf[ham_mask].mean(axis=0)).flatten()

    # Terms most associated with spam
    spam_scores = spam_mean - ham_mean
    top_spam_idx = spam_scores.argsort()[-top_n:][::-1]

    print(f"\n      🔴 Top {top_n} Spam terms:")
    for i, idx in enumerate(top_spam_idx):
        print(f"         {i+1:>2}. {feature_names[idx]:>20} (score: {spam_scores[idx]:.4f})")

    # Terms most associated with ham
    ham_scores = ham_mean - spam_mean
    top_ham_idx = ham_scores.argsort()[-top_n:][::-1]

    print(f"\n      🟢 Top {top_n} Ham terms:")
    for i, idx in enumerate(top_ham_idx):
        print(f"         {i+1:>2}. {feature_names[idx]:>20} (score: {ham_scores[idx]:.4f})")

    return feature_names[top_spam_idx], feature_names[top_ham_idx]


def feature_extraction_pipeline(X_train, X_test, y_train, method='tfidf'):
    """
    Full feature extraction pipeline.
    method: 'tfidf', 'count', 'char_tfidf', 'combined'
    """
    print("\n" + "=" * 60)
    print("📊 FEATURE EXTRACTION")
    print("=" * 60)
    print(f"   Method: {method}")

    vectorizers = {}

    if method == 'tfidf':
        X_train_feat, X_test_feat, vec = create_tfidf_features(X_train, X_test)
        vectorizers['tfidf'] = vec
        top_spam, top_ham = get_top_tfidf_terms(vec, y_train, X_train_feat)

    elif method == 'count':
        X_train_feat, X_test_feat, vec = create_count_features(X_train, X_test)
        vectorizers['count'] = vec
        top_spam, top_ham = None, None

    elif method == 'char_tfidf':
        X_train_feat, X_test_feat, vec = create_character_tfidf_features(X_train, X_test)
        vectorizers['char_tfidf'] = vec
        top_spam, top_ham = None, None

    elif method == 'combined':
        # Combine word-level TF-IDF + character-level TF-IDF
        X_train_w, X_test_w, vec_w = create_tfidf_features(X_train, X_test)
        X_train_c, X_test_c, vec_c = create_character_tfidf_features(X_train, X_test)

        X_train_feat = hstack([X_train_w, X_train_c])
        X_test_feat = hstack([X_test_w, X_test_c])

        vectorizers['tfidf'] = vec_w
        vectorizers['char_tfidf'] = vec_c

        print(f"\n      Combined feature shape: Train={X_train_feat.shape}, Test={X_test_feat.shape}")

        top_spam, top_ham = get_top_tfidf_terms(vec_w, y_train, X_train_w)

    else:
        raise ValueError(f"Unknown method: {method}. Use 'tfidf', 'count', 'char_tfidf', or 'combined'.")

    print(f"\n   ✅ Feature extraction complete!")
    print(f"   Final feature dimensions: {X_train_feat.shape[1]}")

    return X_train_feat, X_test_feat, vectorizers, top_spam, top_ham