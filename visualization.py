"""
Visualization module for house price prediction model.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


def set_style():
    """Set seaborn and matplotlib styling."""
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 10


def plot_actual_vs_predicted(y_true, y_pred, dataset_name="Test Set", save_path=None):
    """
    Plot actual vs predicted values.
    
    Parameters:
    -----------
    y_true : array-like
        Actual values
    y_pred : array-like
        Predicted values
    dataset_name : str
        Name of the dataset (e.g., "Test Set", "Training Set")
    save_path : str, optional
        Path to save the figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Scatter plot
    axes[0].scatter(y_true, y_pred, alpha=0.6, edgecolors='k', s=50)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    axes[0].set_xlabel('Actual Price ($)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Predicted Price ($)', fontsize=11, fontweight='bold')
    axes[0].set_title(f'Actual vs Predicted - {dataset_name}', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Residuals plot
    residuals = y_true - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.6, edgecolors='k', s=50, color='green')
    axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1].set_xlabel('Predicted Price ($)', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Residuals ($)', fontsize=11, fontweight='bold')
    axes[1].set_title('Residuals Plot', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()


def plot_residuals_distribution(y_true, y_pred, save_path=None):
    """
    Plot residuals distribution.
    
    Parameters:
    -----------
    y_true : array-like
        Actual values
    y_pred : array-like
        Predicted values
    save_path : str, optional
        Path to save the figure
    """
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(residuals, bins=20, edgecolor='black', alpha=0.7, color='skyblue')
    axes[0].axvline(x=0, color='r', linestyle='--', lw=2, label='Zero Error')
    axes[0].set_xlabel('Residuals ($)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Frequency', fontsize=11, fontweight='bold')
    axes[0].set_title('Distribution of Residuals', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Q-Q plot
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1])
    axes[1].set_title('Q-Q Plot (Normality Check)', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()


def plot_feature_correlation(df, target_col='price', save_path=None):
    """
    Plot correlation heatmap.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset
    target_col : str
        Target column name
    save_path : str, optional
        Path to save the figure
    """
    plt.figure(figsize=(10, 8))
    
    correlation_matrix = df.corr(numeric_only=True)
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    
    plt.title('Feature Correlation Matrix', fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()


def plot_feature_importance(feature_names, coefficients, save_path=None):
    """
    Plot feature importance based on model coefficients.
    
    Parameters:
    -----------
    feature_names : list
        Names of features
    coefficients : array-like
        Model coefficients
    save_path : str, optional
        Path to save the figure
    """
    # Sort by absolute coefficient value
    indices = np.argsort(np.abs(coefficients))[::-1]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['red' if c < 0 else 'green' for c in coefficients[indices]]
    bars = ax.barh(range(len(indices)), coefficients[indices], color=colors, alpha=0.7, edgecolor='black')
    
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel('Coefficient Value', fontsize=11, fontweight='bold')
    ax.set_title('Feature Importance (Model Coefficients)', fontsize=12, fontweight='bold')
    ax.axvline(x=0, color='black', linestyle='-', lw=0.8)
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, v in enumerate(coefficients[indices]):
        ax.text(v, i, f' {v:.2f}', va='center', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()


def plot_learning_metrics(metrics_dict, save_path=None):
    """
    Plot key metrics for model evaluation.
    
    Parameters:
    -----------
    metrics_dict : dict
        Dictionary containing metrics (MSE, RMSE, MAE, R²)
    save_path : str, optional
        Path to save the figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # MSE
    axes[0, 0].bar(['MSE'], [metrics_dict['MSE']], color='red', alpha=0.7, edgecolor='black')
    axes[0, 0].set_ylabel('Value', fontweight='bold')
    axes[0, 0].set_title('Mean Squared Error', fontweight='bold')
    axes[0, 0].text(0, metrics_dict['MSE'], f"${metrics_dict['MSE']:,.0f}", ha='center', va='bottom', fontweight='bold')
    
    # RMSE
    axes[0, 1].bar(['RMSE'], [metrics_dict['RMSE']], color='orange', alpha=0.7, edgecolor='black')
    axes[0, 1].set_ylabel('Value ($)', fontweight='bold')
    axes[0, 1].set_title('Root Mean Squared Error', fontweight='bold')
    axes[0, 1].text(0, metrics_dict['RMSE'], f"${metrics_dict['RMSE']:,.0f}", ha='center', va='bottom', fontweight='bold')
    
    # MAE
    axes[1, 0].bar(['MAE'], [metrics_dict['MAE']], color='blue', alpha=0.7, edgecolor='black')
    axes[1, 0].set_ylabel('Value ($)', fontweight='bold')
    axes[1, 0].set_title('Mean Absolute Error', fontweight='bold')
    axes[1, 0].text(0, metrics_dict['MAE'], f"${metrics_dict['MAE']:,.0f}", ha='center', va='bottom', fontweight='bold')
    
    # R²
    axes[1, 1].bar(['R² Score'], [metrics_dict['R²']], color='green', alpha=0.7, edgecolor='black')
    axes[1, 1].set_ylabel('Score', fontweight='bold')
    axes[1, 1].set_ylim([0, 1])
    axes[1, 1].set_title('R² Score (Higher is Better)', fontweight='bold')
    axes[1, 1].text(0, metrics_dict['R²'], f"{metrics_dict['R²']:.4f}", ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()
