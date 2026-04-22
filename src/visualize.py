"""
visualize.py
- All visualizations for the spam detection project
- Class distribution, word clouds, ROC curves, confusion matrices
- Model comparison charts
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os

from wordcloud import WordCloud


def set_style():
    """Set consistent plot style."""
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette("husl")


def plot_class_distribution(df, save=True):
    """Plot the distribution of ham vs spam messages."""
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    counts = df['label'].value_counts()
    colors = ['#2ecc71', '#e74c3c']
    labels = ['Ham (Legitimate)', 'Spam']

    # Bar chart
    ax1 = axes[0]
    bars = ax1.bar(labels, [counts.get('ham', 0), counts.get('spam', 0)], color=colors,
                   edgecolor='black', linewidth=0.5)
    ax1.set_title('SMS Class Distribution (Count)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Number of Messages')
    for bar, count in zip(bars, [counts.get('ham', 0), counts.get('spam', 0)]):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 50,
                f'{count:,}', ha='center', va='bottom', fontweight='bold', fontsize=12)

    # Pie chart
    ax2 = axes[1]
    values = [counts.get('ham', 0), counts.get('spam', 0)]
    ax2.pie(values, labels=labels, colors=colors, autopct='%1.1f%%',
            startangle=90, explode=[0, 0.1], textprops={'fontsize': 12})
    ax2.set_title('SMS Class Distribution (Percentage)', fontsize=14, fontweight='bold')

    plt.tight_layout()
    if save:
        os.makedirs("plots", exist_ok=True)
        plt.savefig("plots/class_distribution.png", dpi=150, bbox_inches='tight')
        print("💾 Saved: plots/class_distribution.png")
    plt.show()
    plt.close()


def plot_message_length_distribution(df, save=True):
    """Plot distribution of message lengths by class."""
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Original length distribution
    ax1 = axes[0]
    df[df['label'] == 'ham']['original_length'].hist(
        bins=50, alpha=0.7, color='#2ecc71', label='Ham', ax=ax1, edgecolor='black')
    df[df['label'] == 'spam']['original_length'].hist(
        bins=50, alpha=0.7, color='#e74c3c', label='Spam', ax=ax1, edgecolor='black')
    ax1.set_title('Original Message Length by Class', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Characters')
    ax1.set_ylabel('Frequency')
    ax1.legend()

    # Token count distribution
    ax2 = axes[1]
    df[df['label'] == 'ham']['token_count'].hist(
        bins=40, alpha=0.7, color='#2ecc71', label='Ham', ax=ax2, edgecolor='black')
    df[df['label'] == 'spam']['token_count'].hist(
        bins=40, alpha=0.7, color='#e74c3c', label='Spam', ax=ax2, edgecolor='black')
    ax2.set_title('Token Count by Class (After Preprocessing)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Tokens')
    ax2.set_ylabel('Frequency')
    ax2.legend()

    plt.tight_layout()
    if save:
        os.makedirs("plots", exist_ok=True)
        plt.savefig("plots/length_distribution.png", dpi=150, bbox_inches='tight')
        print("💾 Saved: plots/length_distribution.png")
    plt.show()
    plt.close()


def plot_wordclouds(df, save=True):
    """Generate word clouds for spam and ham messages."""
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Spam word cloud
    spam_text = ' '.join(df[df['label'] == 'spam']['clean_message'].values)
    if spam_text.strip():
        wc_spam = WordCloud(
            width=800, height=400, background_color='white',
            max_words=100, colormap='Reds', max_font_size=100,
            random_state=42
        ).generate(spam_text)
        axes[0].imshow(wc_spam, interpolation='bilinear')
        axes[0].set_title('🔴 Spam Messages - Word Cloud', fontsize=14, fontweight='bold')
        axes[0].axis('off')

    # Ham word cloud
    ham_text = ' '.join(df[df['label'] == 'ham']['clean_message'].values)
    if ham_text.strip():
        wc_ham = WordCloud(
            width=800, height=400, background_color='white',
            max_words=100, colormap='Greens', max_font_size=100,
            random_state=42
        ).generate(ham_text)
        axes[1].imshow(wc_ham, interpolation='bilinear')
        axes[1].set_title('🟢 Ham Messages - Word Cloud', fontsize=14, fontweight='bold')
        axes[1].axis('off')

    plt.tight_layout()
    if save:
        os.makedirs("plots", exist_ok=True)
        plt.savefig("plots/wordclouds.png", dpi=150, bbox_inches='tight')
        print("💾 Saved: plots/wordclouds.png")
    plt.show()
    plt.close()


def plot_top_terms(spam_terms, ham_terms, save=True):
    """Plot top distinguishing terms for spam and ham."""
    if spam_terms is None or ham_terms is None:
        print("   ⚠️ Skipping top terms plot (no terms provided)")
        return

    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Top spam terms
    ax1 = axes[0]
    ax1.barh(range(len(spam_terms)), range(len(spam_terms), 0, -1),
             color='#e74c3c', edgecolor='black', linewidth=0.5)
    ax1.set_yticks(range(len(spam_terms)))
    ax1.set_yticklabels(spam_terms)
    ax1.set_xlabel('Discrimination Score')
    ax1.set_title('🔴 Top Spam Terms', fontsize=14, fontweight='bold')
    ax1.invert_yaxis()

    # Top ham terms
    ax2 = axes[1]
    ax2.barh(range(len(ham_terms)), range(len(ham_terms), 0, -1),
             color='#2ecc71', edgecolor='black', linewidth=0.5)
    ax2.set_yticks(range(len(ham_terms)))
    ax2.set_yticklabels(ham_terms)
    ax2.set_xlabel('Discrimination Score')
    ax2.set_title('🟢 Top Ham Terms', fontsize=14, fontweight='bold')
    ax2.invert_yaxis()

    plt.tight_layout()
    if save:
        os.makedirs("plots", exist_ok=True)
        plt.savefig("plots/top_terms.png", dpi=150, bbox_inches='tight')
        print("💾 Saved: plots/top_terms.png")
    plt.show()
    plt.close()


def plot_confusion_matrices(cms, save=True):
    """Plot confusion matrices for all models."""
    set_style()
    n_models = len(cms)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4.5))

    if n_models == 1:
        axes = [axes]

    for ax, (name, cm) in zip(axes, cms.items()):
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Ham', 'Spam'],
                    yticklabels=['Ham', 'Spam'],
                    annot_kws={'size': 14})
        ax.set_title(f'{name}', fontsize=11, fontweight='bold')
        ax.set_xlabel('Predicted', fontsize=10)
        ax.set_ylabel('Actual', fontsize=10)

    plt.suptitle('Confusion Matrices Comparison', fontsize=16, fontweight='bold', y=1.03)
    plt.tight_layout()

    if save:
        os.makedirs("plots", exist_ok=True)
        plt.savefig("plots/confusion_matrices.png", dpi=150, bbox_inches='tight')
        print("💾 Saved: plots/confusion_matrices.png")
    plt.show()
    plt.close()


def plot_roc_curves(curves_dict, save=True):
    """Plot ROC curves for all models."""
    set_style()
    fig, ax = plt.subplots(figsize=(10, 8))

    colors = ['#e74c3c', '#2ecc71', '#3498db', '#9b59b6', '#f39c12']

    for i, (name, data) in enumerate(curves_dict.items()):
        if 'fpr' in data and data['fpr'] is not None:
            ax.plot(data['fpr'], data['tpr'],
                    color=colors[i % len(colors)],
                    label=f'{name}', linewidth=2.5)

    ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1, alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves Comparison', fontsize=16, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

    plt.tight_layout()
    if save:
        os.makedirs("plots", exist_ok=True)
        plt.savefig("plots/roc_curves.png", dpi=150, bbox_inches='tight')
        print("💾 Saved: plots/roc_curves.png")
    plt.show()
    plt.close()


def plot_precision_recall_curves(curves_dict, save=True):
    """Plot Precision-Recall curves for all models."""
    set_style()
    fig, ax = plt.subplots(figsize=(10, 8))

    colors = ['#e74c3c', '#2ecc71', '#3498db', '#9b59b6', '#f39c12']

    for i, (name, data) in enumerate(curves_dict.items()):
        if 'precision_curve' in data and data['precision_curve'] is not None:
            ax.plot(data['recall_curve'], data['precision_curve'],
                    color=colors[i % len(colors)],
                    label=f'{name}', linewidth=2.5)

    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curves Comparison', fontsize=16, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

    plt.tight_layout()
    if save:
        os.makedirs("plots", exist_ok=True)
        plt.savefig("plots/precision_recall_curves.png", dpi=150, bbox_inches='tight')
        print("💾 Saved: plots/precision_recall_curves.png")
    plt.show()
    plt.close()


def plot_model_comparison(comparison_df, save=True):
    """Plot bar chart comparing model metrics."""
    set_style()
    fig, ax = plt.subplots(figsize=(14, 7))

    metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    x = np.arange(len(comparison_df.index))
    width = 0.15
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']

    for i, metric in enumerate(metrics_to_plot):
        if metric in comparison_df.columns:
            values = comparison_df[metric].values
            # Handle None values
            values = [0 if v is None else v for v in values]
            ax.bar(x + i * width, values, width, label=metric,
                   color=colors[i], alpha=0.85, edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(comparison_df.index, fontsize=10, rotation=15, ha='right')
    ax.legend(loc='lower right', fontsize=10)
    ax.set_ylim([0, 1.15])

    # Add value labels
    for i, metric in enumerate(metrics_to_plot):
        if metric in comparison_df.columns:
            values = comparison_df[metric].values
            for j, v in enumerate(values):
                if v is not None:
                    ax.text(x[j] + i * width, v + 0.01, f'{v:.3f}',
                           ha='center', va='bottom', fontsize=7, rotation=45)

    plt.tight_layout()
    if save:
        os.makedirs("plots", exist_ok=True)
        plt.savefig("plots/model_comparison.png", dpi=150, bbox_inches='tight')
        print("💾 Saved: plots/model_comparison.png")
    plt.show()
    plt.close()


def plot_spam_keyword_analysis(df, save=True):
    """Analyze common spam keywords presence."""
    set_style()

    spam_keywords = ['free', 'win', 'winner', 'cash', 'prize', 'claim',
                     'offer', 'call', 'urgent', 'mobile', 'reply',
                     'txt', 'text', 'stop', 'guaranteed', 'credit',
                     'discount', 'deal', 'limited', 'bonus']

    ham_texts = df[df['label'] == 'ham']['clean_message'].values
    spam_texts = df[df['label'] == 'spam']['clean_message'].values

    ham_pct = []
    spam_pct = []
    for kw in spam_keywords:
        ham_pct.append(np.mean([1 if kw in t else 0 for t in ham_texts]) * 100)
        spam_pct.append(np.mean([1 if kw in t else 0 for t in spam_texts]) * 100)

    fig, ax = plt.subplots(figsize=(14, 7))

    x = np.arange(len(spam_keywords))
    width = 0.35

    ax.bar(x - width/2, ham_pct, width, label='Ham', color='#2ecc71',
           alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.bar(x + width/2, spam_pct, width, label='Spam', color='#e74c3c',
           alpha=0.8, edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Keyword', fontsize=12)
    ax.set_ylabel('% of Messages Containing Keyword', fontsize=12)
    ax.set_title('Spam Keyword Analysis', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(spam_keywords, rotation=45, ha='right', fontsize=10)
    ax.legend(fontsize=11)

    plt.tight_layout()
    if save:
        os.makedirs("plots", exist_ok=True)
        plt.savefig("plots/keyword_analysis.png", dpi=150, bbox_inches='tight')
        print("💾 Saved: plots/keyword_analysis.png")
    plt.show()
    plt.close()


def run_all_visualizations(df, comparison_df, cms, curves, spam_terms, ham_terms):
    """Run all visualization functions."""
    print("\n" + "=" * 60)
    print("📊 GENERATING VISUALIZATIONS")
    print("=" * 60)

    os.makedirs("plots", exist_ok=True)

    print("\n📊 Data Exploration Plots...")
    plot_class_distribution(df)
    plot_message_length_distribution(df)
    plot_wordclouds(df)
    plot_spam_keyword_analysis(df)

    print("\n📊 Feature Analysis Plots...")
    plot_top_terms(spam_terms, ham_terms)

    print("\n📊 Model Evaluation Plots...")
    plot_confusion_matrices(cms)
    plot_roc_curves(curves)
    plot_precision_recall_curves(curves)
    plot_model_comparison(comparison_df)

    print("\n✅ All visualizations generated! Check the 'plots/' folder.")