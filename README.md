# Linear Regression Model for House Price Prediction

A comprehensive machine learning project implementing linear regression to predict house prices using multiple features. This project demonstrates supervised learning, data preprocessing, model evaluation, and predictive analytics.

## 📊 Project Overview

This project teaches:
- **Data Preprocessing**: Loading, cleaning, and preparing data
- **Feature Engineering**: Handling missing values and feature scaling
- **Supervised Learning**: Training linear regression models
- **Model Evaluation**: Using metrics like MSE, RMSE, MAE, and R²
- **Visualization**: Creating insightful plots with matplotlib and seaborn
- **Correlation Analysis**: Understanding feature relationships

## 📁 Project Structure

```
linear_regression_model/
├── main.py                 # Main execution script
├── data_preprocessing.py   # Data loading and preparation
├── model_training.py       # Model training and evaluation
├── visualization.py        # Visualization utilities
├── requirements.txt        # Project dependencies
├── README.md              # This file
└── visualizations/        # Generated plots (created at runtime)
```

## 🚀 Features

### Data Features
- **Area**: Square footage of the property
- **Bedrooms**: Number of bedrooms
- **Bathrooms**: Number of bathrooms
- **Age**: Age of the property in years
- **Garage**: Number of garage spaces
- **Location Score**: Location quality rating (1-10)

### Model Capabilities
- ✅ Handles missing values (mean, median, drop strategies)
- ✅ Automatic train/test split
- ✅ Feature scaling with StandardScaler
- ✅ Multiple evaluation metrics (MSE, RMSE, MAE, R²)
- ✅ Correlation analysis
- ✅ Comprehensive visualizations
- ✅ Prediction error analysis
- ✅ Sample predictions display

## 📋 Installation

### Prerequisites
- Python 3.7+
- pip package manager

### Setup Instructions

1. **Navigate to the project directory**:
   ```bash
   cd /core/incode_intership/linear_regression_model
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🔧 Usage

### Basic Execution

Run the complete pipeline:
```bash
python main.py
```

This will:
1. Load the synthetic house price dataset
2. Handle missing values
3. Analyze feature correlations
4. Split data into training and test sets
5. Scale features
6. Train the linear regression model
7. Evaluate performance
8. Generate visualizations
9. Display predictions

### Using Custom Dataset

To use your own dataset, modify `main.py`:

```python
# Instead of:
df = load_dataset()

# Use:
df = load_dataset(filepath='path/to/your/data.csv')
```

Your CSV should contain columns: `area`, `bedrooms`, `bathrooms`, `age`, `garage`, `location_score`, `price`

## 📊 Output Files

The script generates visualizations in the `visualizations/` directory:

- **actual_vs_predicted.png**: Scatter plot comparing actual vs predicted prices
- **residuals_distribution.png**: Distribution of prediction errors
- **feature_correlation.png**: Heatmap of feature correlations
- **feature_importance.png**: Bar chart of model coefficients
- **learning_metrics.png**: Summary of evaluation metrics

## 📈 Model Performance Metrics

### Key Metrics Explained

- **MSE (Mean Squared Error)**: Average of squared differences between actual and predicted values
  - Lower is better
  - Penalizes large errors more heavily

- **RMSE (Root Mean Squared Error)**: Square root of MSE
  - Expressed in same units as target variable
  - Easier to interpret than MSE

- **MAE (Mean Absolute Error)**: Average absolute differences
  - Robust to outliers
  - Easier interpretation than MSE

- **R² Score**: Coefficient of determination (0 to 1)
  - Measures how well the model explains variance
  - 1.0 = perfect fit, 0.0 = model explains no variance

### Example Output
```
==================================================
Test Set - EVALUATION METRICS
==================================================
Mean Squared Error (MSE):  $2,500,000,000.00
Root Mean Squared Error:   $50,000.00
Mean Absolute Error (MAE): $38,000.00
R² Score:                  0.9234
==================================================
```

## 🔍 Code Modules

### data_preprocessing.py
- `load_dataset()`: Load or generate house price dataset
- `handle_missing_values()`: Fill missing data using specified strategy
- `analyze_correlation()`: Calculate feature-target correlations
- `prepare_data()`: Split into train/test sets
- `scale_features()`: Apply StandardScaler normalization

### model_training.py
- `HousePriceModel`: Main model class
  - `train()`: Fit model to training data
  - `predict()`: Make predictions
  - `get_coefficients()`: Display feature coefficients
- `evaluate_model()`: Calculate performance metrics
- `calculate_prediction_errors()`: Analyze prediction errors

### visualization.py
- `plot_actual_vs_predicted()`: Actual vs predicted scatter plot
- `plot_residuals_distribution()`: Residuals histogram and Q-Q plot
- `plot_feature_correlation()`: Correlation heatmap
- `plot_feature_importance()`: Feature coefficient bar chart
- `plot_learning_metrics()`: Summary metrics visualization

## 💡 Key Concepts

### Supervised Learning
The model learns from labeled data (features → price) and uses this to predict prices for new, unseen properties.

### Linear Regression
Fits a linear relationship: `y = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ`

### Train/Test Split
- Training set (80%): Used to train the model
- Test set (20%): Used to evaluate performance

### Feature Scaling
Normalizes features to have mean=0 and std=1, improving model stability and convergence.

### Coefficient Interpretation
Each coefficient represents the price change per unit increase in that feature:
- `area: 100` → Each sq ft increases price by ~$100
- `bedrooms: 20000` → Each bedroom increases price by ~$20,000

## 🎯 Improvements & Extensions

1. **Polynomial Features**: Create non-linear relationships
2. **Ridge/Lasso Regression**: Add regularization to prevent overfitting
3. **Cross-Validation**: Better model evaluation
4. **Outlier Detection**: Remove anomalous data points
5. **Feature Engineering**: Create new features from existing ones
6. **Hyperparameter Tuning**: Optimize model parameters
7. **Multiple Models**: Compare with other algorithms (Random Forest, Gradient Boosting)

## 📚 Learning Resources

- [Scikit-Learn Linear Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [NumPy Guide](https://numpy.org/doc/)
- [Matplotlib Tutorial](https://matplotlib.org/stable/tutorials/index.html)
- [Seaborn Gallery](https://seaborn.pydata.org/examples.html)

## ⚠️ Notes

- The synthetic dataset is generated with a random seed for reproducibility
- Missing values are introduced artificially in the synthetic dataset
- All monetary values are in USD
- The model assumes a linear relationship between features and price
- For production use, consider collecting real data and additional validation

## 🤝 Contributing

Feel free to modify and extend this project:
- Add new features
- Improve model performance
- Create additional visualizations
- Implement alternative algorithms

## 📝 License

This project is provided as-is for educational purposes.

## 👨‍💻 Author

Created as an internship learning project to teach supervised learning and predictive analytics.

---

**Happy Learning! 🎓**
