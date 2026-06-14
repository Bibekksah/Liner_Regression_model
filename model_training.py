"""
Model training and evaluation module for house price prediction.
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import pandas as pd


class HousePriceModel:
    """Linear regression model for house price prediction."""
    
    def __init__(self):
        """Initialize the linear regression model."""
        self.model = LinearRegression()
        self.is_trained = False
        self.feature_names = None
    
    def train(self, X_train, y_train):
        """
        Train the linear regression model.
        
        Parameters:
        -----------
        X_train : array-like
            Training features
        y_train : array-like
            Training target values
        """
        self.model.fit(X_train, y_train)
        self.is_trained = True
        print("Model training completed successfully!")
    
    def predict(self, X_test):
        """
        Make predictions on test data.
        
        Parameters:
        -----------
        X_test : array-like
            Test features
        
        Returns:
        --------
        array
            Predicted values
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions!")
        return self.model.predict(X_test)
    
    def get_coefficients(self, feature_names=None):
        """
        Get model coefficients for each feature.
        
        Parameters:
        -----------
        feature_names : list, optional
            Names of features for better readability
        
        Returns:
        --------
        dict
            Feature names mapped to their coefficients
        """
        if feature_names is None:
            feature_names = [f"Feature_{i}" for i in range(len(self.model.coef_))]
        
        coefficients = dict(zip(feature_names, self.model.coef_))
        intercept = self.model.intercept_
        
        print("\n" + "="*50)
        print("MODEL COEFFICIENTS")
        print("="*50)
        for feature, coef in coefficients.items():
            print(f"{feature:20s}: {coef:12.2f}")
        print(f"{'Intercept':20s}: {intercept:12.2f}")
        print("="*50)
        
        return coefficients, intercept


def evaluate_model(y_true, y_pred, model_name="Linear Regression"):
    """
    Evaluate model performance using multiple metrics.
    
    Parameters:
    -----------
    y_true : array-like
        Actual values
    y_pred : array-like
        Predicted values
    model_name : str
        Name of the model for display
    
    Returns:
    --------
    dict
        Dictionary containing evaluation metrics
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    # Calculate adjusted R²
    n = len(y_true)
    k = 1  # Will be updated if used in cross-validation
    adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1)
    
    metrics = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2,
        'Adjusted R²': adjusted_r2
    }
    
    print(f"\n{'='*50}")
    print(f"{model_name} - EVALUATION METRICS")
    print(f"{'='*50}")
    print(f"Mean Squared Error (MSE):  ${mse:,.2f}")
    print(f"Root Mean Squared Error:   ${rmse:,.2f}")
    print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
    print(f"R² Score:                  {r2:.4f}")
    print(f"Adjusted R²:               {adjusted_r2:.4f}")
    print(f"{'='*50}\n")
    
    return metrics


def calculate_prediction_errors(y_true, y_pred):
    """
    Calculate and analyze prediction errors.
    
    Parameters:
    -----------
    y_true : array-like
        Actual values
    y_pred : array-like
        Predicted values
    
    Returns:
    --------
    dict
        Error statistics
    """
    errors = y_true - y_pred
    abs_errors = np.abs(errors)
    
    error_stats = {
        'mean_error': errors.mean(),
        'std_error': errors.std(),
        'max_error': abs_errors.max(),
        'min_error': abs_errors.min(),
        'median_error': np.median(abs_errors)
    }
    
    print("\n" + "="*50)
    print("PREDICTION ERROR ANALYSIS")
    print("="*50)
    print(f"Mean Error:        ${error_stats['mean_error']:,.2f}")
    print(f"Std Error:         ${error_stats['std_error']:,.2f}")
    print(f"Max Error:         ${error_stats['max_error']:,.2f}")
    print(f"Min Error:         ${error_stats['min_error']:,.2f}")
    print(f"Median Error:      ${error_stats['median_error']:,.2f}")
    print("="*50 + "\n")
    
    return error_stats
