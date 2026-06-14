"""
Main script for linear regression house price prediction model.
Demonstrates supervised learning, data preprocessing, model training, and evaluation.
"""

import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path

# Import custom modules
from data_preprocessing import (
    load_dataset, handle_missing_values, analyze_correlation,
    prepare_data, scale_features
)
from model_training import HousePriceModel, evaluate_model, calculate_prediction_errors
from visualization import (
    set_style, plot_actual_vs_predicted, plot_residuals_distribution,
    plot_feature_correlation, plot_feature_importance, plot_learning_metrics
)


def main():
    """Main execution function."""
    
    print("=" * 70)
    print("LINEAR REGRESSION MODEL FOR HOUSE PRICE PREDICTION")
    print("=" * 70)
    
    # ==================== STEP 1: LOAD DATA ====================
    print("\n[STEP 1] Loading Dataset...")
    df = load_dataset()
    print(f"Dataset shape: {df.shape}")
    print(f"\nFirst few rows:\n{df.head()}")
    print(f"\nDataset Statistics:\n{df.describe()}")
    
    # ==================== STEP 2: HANDLE MISSING VALUES ====================
    print("\n[STEP 2] Handling Missing Values...")
    df = handle_missing_values(df, strategy='mean')
    
    # ==================== STEP 3: EXPLORATORY DATA ANALYSIS ====================
    print("\n[STEP 3] Exploratory Data Analysis...")
    correlation = analyze_correlation(df, target_col='price')
    
    # ==================== STEP 4: PREPARE DATA ====================
    print("\n[STEP 4] Preparing Data...")
    X_train, X_test, y_train, y_test = prepare_data(df, test_size=0.2, random_state=42)
    
    feature_names = X_train.columns.tolist()
    
    # ==================== STEP 5: FEATURE SCALING ====================
    print("\n[STEP 5] Scaling Features...")
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    # ==================== STEP 6: TRAIN MODEL ====================
    print("\n[STEP 6] Training Linear Regression Model...")
    model = HousePriceModel()
    model.train(X_train_scaled, y_train)
    
    # ==================== STEP 7: MAKE PREDICTIONS ====================
    print("\n[STEP 7] Making Predictions...")
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)
    
    # ==================== STEP 8: EVALUATE MODEL ====================
    print("\n[STEP 8] Evaluating Model...")
    train_metrics = evaluate_model(y_train, y_train_pred, "Training Set")
    test_metrics = evaluate_model(y_test, y_test_pred, "Test Set")
    
    # ==================== STEP 9: ERROR ANALYSIS ====================
    print("\n[STEP 9] Analyzing Prediction Errors...")
    test_errors = calculate_prediction_errors(y_test, y_test_pred)
    
    # ==================== STEP 10: DISPLAY MODEL COEFFICIENTS ====================
    print("\n[STEP 10] Model Coefficients...")
    coefficients, intercept = model.get_coefficients(feature_names)
    
    # ==================== STEP 11: VISUALIZATION ====================
    print("\n[STEP 11] Creating Visualizations...")
    set_style()
    
    # Create output directory for visualizations
    output_dir = Path('./visualizations')
    output_dir.mkdir(exist_ok=True)
    
    print("\nGenerating plots...")
    
    # 1. Actual vs Predicted
    plot_actual_vs_predicted(
        y_test, y_test_pred, 
        dataset_name="Test Set",
        save_path=str(output_dir / 'actual_vs_predicted.png')
    )
    
    # 2. Residuals Distribution
    plot_residuals_distribution(
        y_test, y_test_pred,
        save_path=str(output_dir / 'residuals_distribution.png')
    )
    
    # 3. Feature Correlation
    plot_feature_correlation(
        df,
        target_col='price',
        save_path=str(output_dir / 'feature_correlation.png')
    )
    
    # 4. Feature Importance
    plot_feature_importance(
        feature_names,
        model.model.coef_,
        save_path=str(output_dir / 'feature_importance.png')
    )
    
    # 5. Learning Metrics
    plot_learning_metrics(
        test_metrics,
        save_path=str(output_dir / 'learning_metrics.png')
    )
    
    # ==================== STEP 12: SUMMARY REPORT ====================
    print("\n" + "=" * 70)
    print("MODEL SUMMARY REPORT")
    print("=" * 70)
    
    print(f"\nDATASET INFORMATION:")
    print(f"  - Total samples: {len(df)}")
    print(f"  - Training samples: {len(X_train)}")
    print(f"  - Test samples: {len(X_test)}")
    print(f"  - Number of features: {len(feature_names)}")
    print(f"  - Features: {', '.join(feature_names)}")
    
    print(f"\nMODEL PERFORMANCE (TEST SET):")
    print(f"  - R² Score: {test_metrics['R²']:.4f}")
    print(f"  - RMSE: ${test_metrics['RMSE']:,.2f}")
    print(f"  - MAE: ${test_metrics['MAE']:,.2f}")
    print(f"  - Intercept: ${intercept:,.2f}")
    
    print(f"\nTOP 3 IMPORTANT FEATURES:")
    sorted_features = sorted(zip(feature_names, model.model.coef_), 
                           key=lambda x: abs(x[1]), reverse=True)
    for i, (feature, coef) in enumerate(sorted_features[:3], 1):
        print(f"  {i}. {feature}: ${coef:,.2f} per unit")
    
    print(f"\nPREDICTION ACCURACY:")
    print(f"  - Average prediction error: ${abs(test_errors['mean_error']):,.2f}")
    print(f"  - Max prediction error: ${test_errors['max_error']:,.2f}")
    
    print(f"\nVISUALIZATIONS SAVED TO: {output_dir.absolute()}")
    print("\n" + "=" * 70)
    
    # ==================== STEP 13: MAKE SAMPLE PREDICTIONS ====================
    print("\n[STEP 13] Making Sample Predictions...")
    print("\nExample predictions on test set (first 5 samples):")
    print(f"{'Actual Price':>15} | {'Predicted Price':>18} | {'Error':>15} | {'Error %':>10}")
    print("-" * 65)
    
    for i in range(min(5, len(y_test))):
        actual = y_test.iloc[i]
        predicted = y_test_pred[i]
        error = actual - predicted
        error_pct = (abs(error) / actual) * 100
        print(f"${actual:>13,.2f} | ${predicted:>16,.2f} | ${error:>13,.2f} | {error_pct:>8.2f}%")
    
    print("\n" + "=" * 70)
    print("MODEL TRAINING AND EVALUATION COMPLETED!")
    print("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nError occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
