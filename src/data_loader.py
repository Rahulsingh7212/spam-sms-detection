"""
data_loader.py
- Loads the SMS Spam Collection dataset
- Explores and reports basic statistics
"""

import pandas as pd
import os


def load_data(filepath="data/spam.csv"):
    """Load the SMS spam dataset from CSV."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'.\n"
            "Please download it from:\n"
            "https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset\n"
            "Place 'spam.csv' in the 'data/' folder."
        )

    # The CSV may have extra columns; load only first two
    df = pd.read_csv(filepath, encoding='latin-1')
    
    # Keep only the first two columns
    df = df.iloc[:, :2]
    
    # Rename columns to standard names
    df.columns = ['label', 'message']
    
    # Strip whitespace
    df['label'] = df['label'].str.strip()
    df['message'] = df['message'].str.strip()
    
    # Drop any rows with NaN
    df = df.dropna(subset=['label', 'message'])
    
    # Reset index
    df = df.reset_index(drop=True)
    
    print(f"✅ Dataset loaded successfully: {df.shape[0]} messages, {df.shape[1]} columns")
    return df


def explore_data(df):
    """Print detailed exploration of the dataset."""
    print("\n" + "=" * 60)
    print("📊 DATASET EXPLORATION")
    print("=" * 60)

    print(f"\n🔹 Total Messages: {len(df)}")
    print(f"🔹 Columns: {list(df.columns)}")

    print("\n🔹 First 5 Rows:")
    print(df.head().to_string())

    print("\n🔹 Label Distribution:")
    label_counts = df['label'].value_counts()
    for label, count in label_counts.items():
        pct = count / len(df) * 100
        name = "Legitimate (ham)" if label == "ham" else "Spam"
        print(f"   {label:>4} ({name}): {count} ({pct:.2f}%)")

    print("\n🔹 Message Length Statistics:")
    df['length'] = df['message'].apply(len)
    print(f"   Mean length:   {df['length'].mean():.1f} characters")
    print(f"   Min length:    {df['length'].min()} characters")
    print(f"   Max length:    {df['length'].max()} characters")
    print(f"   Median length: {df['length'].median():.1f} characters")

    print("\n🔹 Length by Label:")
    for label in ['ham', 'spam']:
        subset = df[df['label'] == label]['length']
        name = "Legitimate" if label == "ham" else "Spam"
        print(f"   {name}: mean={subset.mean():.1f}, median={subset.median():.1f}")

    print("\n🔹 Missing Values:")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.sum() > 0 else "   No missing values ✅")

    print("\n🔹 Sample Spam Messages:")
    spam_msgs = df[df['label'] == 'spam']['message'].values[:3]
    for i, msg in enumerate(spam_msgs, 1):
        print(f"   {i}. {msg[:100]}{'...' if len(msg) > 100 else ''}")

    print("\n🔹 Sample Legitimate Messages:")
    ham_msgs = df[df['label'] == 'ham']['message'].values[:3]
    for i, msg in enumerate(ham_msgs, 1):
        print(f"   {i}. {msg[:100]}{'...' if len(msg) > 100 else ''}")

    return label_counts