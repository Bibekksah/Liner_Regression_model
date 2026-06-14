"""
Data preprocessing module for house price prediction model.
Handles data loading, cleaning, and preparation.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings('ignore')


def load_dataset(filepath=None):
    """
    Load the dataset. If no filepath provided, generate synthetic data.
    
    Parameters:
    -----------
    filepath : str, optional
        Path to CSV file. If None, generates synthetic dataset.
    
    Returns:
    --------
    pd.DataFrame
        Loaded dataset
    """
    if filepath:
        return pd.read_csv(filepath)
    else:
        # Generate synthetic house price dataset
        np.random.seed(42)
        n_samples = 200
        
        data = {
            'area': np.random.uniform(500, 5000, n_samples),  # sq ft
            'bedrooms': np.random.randint(1, 7, n_samples),
            'bathrooms': np.random.randint(1, 4, n_samples),
            'age': np.random.randint(0, 50, n_samples),  # years
            'garage': np.random.randint(0, 4, n_samples),
            'location_score': np.random.uniform(1, 10, n_samples),  # 1-10 rating
        }
        
        df = pd.DataFrame(data)
        
        # Generate price with linear relationship + noise
        df['price'] = (
            100 * df['area'] +
            20000 * df['bedrooms'] +
            15000 * df['bathrooms'] +
            -500 * df['age'] +
            8000 * df['garage'] +
            30000 * df['location_score'] +
            np.random.normal(0, 50000, n_samples)  # noise
        )
        
        # Introduce some missing values
        missing_indices = np.random.choice(len(df), 5, replace=False)
        df.loc[missing_indices, 'age'] = np.nan
        
        return df


def handle_missing_values(df, strategy='mean'):
    """
    Handle missing values in the dataset.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    strategy : str
        Strategy for handling missing values ('mean', 'median', 'drop')
    
    Returns:
    --------
    pd.DataFrame
        Dataset with missing values handled
    """
    print(f"\nMissing values before handling:")
    print(df.isnull().sum())
    
    if strategy == 'mean':
        df_filled = df.fillna(df.mean(numeric_only=True))
    elif strategy == 'median':
        df_filled = df.fillna(df.median(numeric_only=True))
    elif strategy == 'drop':
        df_filled = df.dropna()
    else:
        raise ValueError("Strategy must be 'mean', 'median', or 'drop'")
    
    print(f"\nMissing values after handling:")
    print(df_filled.isnull().sum())
    
    return df_filled


def analyze_correlation(df, target_col='price'):
    """
    Analyze correlation between features and target variable.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    target_col : str
        Target column name
    
    Returns:
    --------
    pd.Series
        Correlation of each feature with target
    """
    correlation = df.corr()[target_col].sort_values(ascending=False)
    print("\nCorrelation with Price:")
    print(correlation)
    return correlation


def prepare_data(df, test_size=0.2, target_col='price', random_state=42):
    """
    Prepare data for model training.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    test_size : float
        Proportion of data for testing (0.0 - 1.0)
    target_col : str
        Target column name
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    tuple
        X_train, X_test, y_train, y_test
    """
    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"\nTraining set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    print(f"Features: {list(X.columns)}")
    
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """
    Scale features using StandardScaler.
    
    Parameters:
    -----------
    X_train : pd.DataFrame
        Training features
    X_test : pd.DataFrame
        Test features
    
    Returns:
    --------
    tuple
        Scaled X_train, X_test and the scaler object
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\nFeature scaling applied (StandardScaler)")
    print(f"Scaler mean: {scaler.mean_}")
    print(f"Scaler scale: {scaler.scale_}")
    
    return X_train_scaled, X_test_scaled, scaler
