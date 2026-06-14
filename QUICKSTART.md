# Quick Start Guide

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run the Main Model
```bash
python main.py
```

### Step 3: (Optional) Explore the Data
```bash
python data_exploration.py
```

---

## 📊 What You'll Get

### Console Output
- Dataset information and statistics
- Missing value handling details
- Feature correlations
- Model coefficients and their interpretation
- Performance metrics (R², RMSE, MAE, MSE)
- Sample predictions on test data
- Prediction error analysis

### Generated Visualizations (in `visualizations/` folder)
1. **actual_vs_predicted.png** - Shows how well predictions match actual values
2. **residuals_distribution.png** - Analyzes prediction errors
3. **feature_correlation.png** - Heatmap of how features relate to each other
4. **feature_importance.png** - Shows which features have the most impact on price
5. **learning_metrics.png** - Summary of model performance metrics

---

## 💻 Project Structure

```
linear_regression_model/
├── main.py                 ← Run this first!
├── data_preprocessing.py   ← Data loading & cleaning
├── model_training.py       ← Model & evaluation logic
├── visualization.py        ← Plotting functions
├── data_exploration.py     ← Detailed EDA (optional)
├── requirements.txt        ← Dependencies
└── README.md              ← Full documentation
```

---

## 🎯 Key Takeaways

### What This Project Teaches:

1. **Data Preprocessing**
   - Loading datasets
   - Handling missing values
   - Splitting train/test sets

2. **Model Training**
   - Linear regression basics
   - Feature scaling
   - Coefficient interpretation

3. **Model Evaluation**
   - MSE, RMSE, MAE metrics
   - R² score interpretation
   - Residual analysis

4. **Visualization**
   - Actual vs predicted plots
   - Correlation heatmaps
   - Error distributions

---

## 📝 Example Output (from main.py)

```
==================================================
LINEAR REGRESSION MODEL FOR HOUSE PRICE PREDICTION
==================================================

[STEP 1] Loading Dataset...
Dataset shape: (200, 7)

[STEP 2] Handling Missing Values...
Missing values before handling:
...

[STEP 3] Exploratory Data Analysis...
Correlation with Price:
price           1.000000
location_score  0.905234
bedrooms        0.850123
...

[STEP 8] Evaluating Model...
==================================================
Test Set - EVALUATION METRICS
==================================================
Mean Squared Error (MSE):  $2,345,678,901.00
Root Mean Squared Error:   $48,432.15
Mean Absolute Error (MAE): $36,234.89
R² Score:                  0.9234
==================================================
```

---

## 🔧 Troubleshooting

**Error: ModuleNotFoundError**
- Solution: Run `pip install -r requirements.txt`

**Error: No module named 'scipy'**
- Solution: Dependencies should install automatically, but you can run:
  ```bash
  pip install scipy
  ```

**No visualizations appearing**
- Solution: Visualizations are saved to `visualizations/` folder and will display
- Check the folder after running the script

---

## 🎓 Learning Path

1. **Start**: Run `python main.py`
2. **Explore**: Look at the generated visualizations
3. **Understand**: Read through `main.py` code comments
4. **Deep Dive**: Study `data_preprocessing.py` and `model_training.py`
5. **Experiment**: Modify hyperparameters in `main.py`
6. **Analyze**: Run `python data_exploration.py` for detailed EDA

---

## 💡 Advanced: Modify the Project

### Change train/test split ratio:
In `main.py`:
```python
X_train, X_test, y_train, y_test = prepare_data(df, test_size=0.3)  # 30% test
```

### Use different missing value strategy:
```python
df = handle_missing_values(df, strategy='median')  # or 'drop'
```

### Use custom dataset:
```python
df = load_dataset(filepath='path/to/your/data.csv')
```

### Disable feature scaling:
Comment out these lines in `main.py`:
```python
# X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
# Then use X_train and X_test directly for model training
```

---

## 📚 Files Overview

| File | Purpose |
|------|---------|
| `main.py` | Complete pipeline execution |
| `data_preprocessing.py` | Data loading, cleaning, preparation |
| `model_training.py` | Model training and evaluation |
| `visualization.py` | All plotting functions |
| `data_exploration.py` | Detailed exploratory analysis |
| `requirements.txt` | Package dependencies |
| `README.md` | Full documentation |

---

**Ready to predict house prices? Run `python main.py` now! 🏠📊**
