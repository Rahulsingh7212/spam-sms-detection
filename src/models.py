"""
models.py
- Defines and trains multiple classification models
- Naive Bayes (Multinomial, Complement)
- Logistic Regression
- Support Vector Machine (SVM)
- Saves trained models to disk
"""

from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_score
import joblib
import os
import time


def get_models():
    """Return a dictionary of models to train."""
    models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=1.0),

        "Complement Naive Bayes": ComplementNB(alpha=1.0),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver='lbfgs',
            random_state=42
        ),

        "Linear SVM": CalibratedClassifierCV(
            estimator=LinearSVC(
                C=1.0,
                max_iter=2000,
                random_state=42
            ),
            cv=3
        )
        # CalibratedClassifierCV wraps LinearSVC so we can get predict_proba
        # for ROC-AUC and probability scores
    }
    return models


def train_model(model, X_train, y_train, model_name="Model"):
    """Train a single model and report time taken."""
    print(f"\n   🚀 Training {model_name}...")
    start_time = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start_time
    print(f"      ✅ Trained in {elapsed:.2f} seconds")
    return model


def cross_validate_model(model, X_train, y_train, model_name="Model", cv=5):
    """Perform cross-validation and print results."""
    print(f"\n   📊 Cross-Validating {model_name} ({cv}-fold)...")
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1', n_jobs=-1)
    print(f"      F1 Scores: {scores}")
    print(f"      Mean F1: {scores.mean():.4f} (±{scores.std():.4f})")
    return scores


def train_all_models(X_train, y_train):
    """Train all models and return them in a dictionary."""
    print("\n" + "=" * 60)
    print("🤖 MODEL TRAINING")
    print("=" * 60)

    models = get_models()
    trained_models = {}

    os.makedirs("models", exist_ok=True)

    for name, model in models.items():
        # Train
        trained_model = train_model(model, X_train, y_train, name)

        # Cross-validate
        try:
            cross_validate_model(trained_model, X_train, y_train, name, cv=5)
        except Exception as e:
            print(f"      ⚠️ Cross-validation skipped: {e}")

        # Save model
        filename = name.lower().replace(" ", "_") + ".pkl"
        filepath = os.path.join("models", filename)
        joblib.dump(trained_model, filepath)
        print(f"      💾 Saved: {filepath}")

        trained_models[name] = trained_model

    print("\n✅ All models trained and saved!\n")
    return trained_models


def load_model(filepath):
    """Load a saved model from disk."""
    return joblib.load(filepath)


def predict(model, X):
    """Make predictions using a trained model."""
    return model.predict(X)


def predict_probability(model, X):
    """Get prediction probabilities (if supported)."""
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)[:, 1]  # Probability of spam
    else:
        return None