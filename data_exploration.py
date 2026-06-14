"""
Optional script for exploratory data analysis (EDA).
Run this independently to perform detailed data exploration.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from data_preprocessing import load_dataset, handle_missing_values


def explore_dataset():
    """Perform comprehensive exploratory data analysis."""
    
    print("=" * 70)
    print("EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 70)
    
    # Load data
    df = load_dataset()
    
    # Basic Info
    print("\n1. DATASET OVERVIEW")
    print("-" * 70)
    print(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nMemory Usage: {df.memory_usage().sum() / 1024:.2f} KB")
    
    # Missing Values
    print("\n2. MISSING VALUES")
    print("-" * 70)
    missing = df.isnull().sum()
    if missing.sum() > 0:
        missing_pct = (missing / len(df)) * 100
        print("Missing values per column:")
        for col in missing[missing > 0].index:
            print(f"  {col}: {missing[col]} ({missing_pct[col]:.2f}%)")
    else:
        print("No missing values found")
    
    # Handle missing values
    df = handle_missing_values(df, strategy='mean')
    
    # Descriptive Statistics
    print("\n3. DESCRIPTIVE STATISTICS")
    print("-" * 70)
    print(df.describe().round(2))
    
    # Correlation Analysis
    print("\n4. CORRELATION ANALYSIS")
    print("-" * 70)
    correlation_matrix = df.corr(numeric_only=True)
    print("\nCorrelation Matrix:")
    print(correlation_matrix.round(3))
    
    # Target variable analysis
    print("\n5. TARGET VARIABLE (PRICE) ANALYSIS")
    print("-" * 70)
    price = df['price']
    print(f"Mean Price: ${price.mean():,.2f}")
    print(f"Median Price: ${price.median():,.2f}")
    print(f"Std Dev: ${price.std():,.2f}")
    print(f"Min Price: ${price.min():,.2f}")
    print(f"Max Price: ${price.max():,.2f}")
    print(f"Price Range: ${price.max() - price.min():,.2f}")
    
    # Skewness and Kurtosis
    from scipy.stats import skew, kurtosis
    print(f"Skewness: {skew(price):.4f}")
    print(f"Kurtosis: {kurtosis(price):.4f}")
    
    # Distribution analysis
    print("\n6. FEATURE DISTRIBUTION")
    print("-" * 70)
    for col in df.columns:
        if col != 'price':
            print(f"\n{col}:")
            print(f"  Mean: {df[col].mean():.2f}")
            print(f"  Median: {df[col].median():.2f}")
            print(f"  Std Dev: {df[col].std():.2f}")
            print(f"  Range: [{df[col].min():.2f}, {df[col].max():.2f}]")
    
    # Visualizations
    print("\n7. GENERATING VISUALIZATIONS")
    print("-" * 70)
    
    sns.set_style("whitegrid")
    
    # Distribution of target variable
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(price, bins=30, edgecolor='black', color='skyblue')
    axes[0].set_xlabel('Price ($)', fontweight='bold')
    axes[0].set_ylabel('Frequency', fontweight='bold')
    axes[0].set_title('Distribution of House Prices', fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].boxplot(price, vert=True)
    axes[1].set_ylabel('Price ($)', fontweight='bold')
    axes[1].set_title('Box Plot of House Prices', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Pairplot (if not too many features)
    print("Generating pairplot... (this may take a moment)")
    pairplot = sns.pairplot(df, diag_kind='hist', plot_kws={'alpha': 0.6})
    pairplot.fig.suptitle('Pairplot of All Features', y=1.001, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    # Correlation heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, linewidths=1)
    plt.title('Feature Correlation Heatmap', fontweight='bold', fontsize=12)
    plt.tight_layout()
    plt.show()
    
    print("\nEDA completed!")


if __name__ == "__main__":
    explore_dataset()
