"""
preprocessing.py
- Text cleaning: lowercase, remove punctuation, remove stopwords
- Tokenization and lemmatization
- Encodes labels to 0 (ham) and 1 (spam)
- Train-test split
"""

import re
import string
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data (runs only if not already downloaded)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('omw-1.4', quiet=True)


# Initialize global objects
LEMMATIZER = WordNetLemmatizer()
STOP_WORDS = set(stopwords.words('english'))


def clean_text(text):
    """
    Clean a single SMS message:
    1. Convert to lowercase
    2. Remove URLs
    3. Remove HTML tags
    4. Remove email addresses
    5. Remove phone numbers
    6. Remove numbers
    7. Remove punctuation
    8. Remove extra whitespace
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)
    
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove phone numbers (various patterns)
    text = re.sub(r'\b\d{10,}\b', '', text)
    text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)
    
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def tokenize_and_lemmatize(text, remove_stopwords=True):
    """
    Tokenize text and apply lemmatization.
    Optionally remove stopwords.
    """
    tokens = text.split()
    
    if remove_stopwords:
        tokens = [word for word in tokens if word not in STOP_WORDS]
    
    # Lemmatize
    tokens = [LEMMATIZER.lemmatize(word) for word in tokens]
    
    return tokens


def preprocess_text(text, remove_stopwords=True):
    """Full preprocessing pipeline for a single text."""
    cleaned = clean_text(text)
    tokens = tokenize_and_lemmatize(cleaned, remove_stopwords)
    return ' '.join(tokens)


def preprocess_dataframe(df, remove_stopwords=True):
    """
    Apply full preprocessing to the message column.
    Creates new columns: 'clean_message', 'tokens', 'message_length'
    """
    print("\n" + "=" * 60)
    print("🔧 TEXT PREPROCESSING")
    print("=" * 60)

    df = df.copy()

    print("   📝 Cleaning text (lowercase, remove URLs, punctuation, etc.)...")
    df['clean_message'] = df['message'].apply(
        lambda x: preprocess_text(x, remove_stopwords)
    )

    print("   📝 Tokenizing...")
    df['tokens'] = df['clean_message'].apply(lambda x: x.split())

    print("   📝 Computing message lengths...")
    df['original_length'] = df['message'].apply(len)
    df['clean_length'] = df['clean_message'].apply(len)
    df['token_count'] = df['tokens'].apply(len)

    # Encode labels: ham=0, spam=1
    df['label_encoded'] = df['label'].map({'ham': 0, 'spam': 1})

    print(f"   ✅ Preprocessed {len(df)} messages")
    print(f"   📊 Avg original length: {df['original_length'].mean():.1f} chars")
    print(f"   📊 Avg clean length:    {df['clean_length'].mean():.1f} chars")
    print(f"   📊 Avg token count:     {df['token_count'].mean():.1f} tokens")

    return df


def split_data(df, test_size=0.2, random_state=42):
    """Split data into training and testing sets."""
    X = df['clean_message']
    y = df['label_encoded']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    print(f"\n✅ Data split:")
    print(f"   Train: {len(X_train)} (Ham: {(y_train==0).sum()}, Spam: {(y_train==1).sum()})")
    print(f"   Test:  {len(X_test)} (Ham: {(y_test==0).sum()}, Spam: {(y_test==1).sum()})")

    return X_train, X_test, y_train, y_test


def preprocess_pipeline(df):
    """
    Full preprocessing pipeline:
    1. Preprocess text
    2. Split into train/test
    Returns preprocessed df and split data.
    """
    df = preprocess_dataframe(df)
    X_train, X_test, y_train, y_test = split_data(df)
    return df, X_train, X_test, y_train, y_test