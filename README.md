# Task 04: Capstone – Model with Error Analysis

## Project Overview

This project focuses on building and tuning a machine learning classification model and performing detailed error analysis.

The main objective is to develop a tuned model that outperforms a baseline model, identify prediction errors, analyze feature importance, and provide a final recommendation.

## Dataset Information

- Total records: 5,000
- Training records: 4,000
- Testing records: 1,000
- Class 0: 88.96%
- Class 1: 11.04%

The dataset contains an imbalanced binary classification target.

## Models Used

1. Logistic Regression – Baseline Model
2. Random Forest – Tuned Model

## Hyperparameter Tuning

GridSearchCV with 5-fold Stratified Cross-Validation was used.

Best parameters:

- n_estimators: 200
- max_depth: 20
- min_samples_split: 2
- min_samples_leaf: 1

Best cross-validation F1 score: 0.6256

## Model Performance Comparison

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.7160 | 0.9320 |
| Precision | 0.2281 | 0.8182 |
| Recall | 0.6636 | 0.4909 |
| F1 Score | 0.3395 | 0.6136 |
| ROC-AUC | 0.7543 | 0.8961 |
| PR-AUC | 0.2413 | 0.6837 |

## Error Analysis

The tuned Random Forest model produced:

- Correct predictions: 932
- False Positives: 12
- False Negatives: 56

The model has good precision but misses some actual positive cases. Further recall optimization is recommended.

## Feature Importance

The most important features were:

1. Feature_4
2. Feature_6
3. Feature_10
4. Feature_2
5. Feature_1

Feature_4 had the highest feature importance score.

## Final Recommendation

The tuned Random Forest model outperformed the baseline Logistic Regression model, achieving an F1 score of 0.6136 and an accuracy of 93.20%.

It is a promising candidate for further evaluation. However, because the recall is 49.09%, additional optimization is necessary to reduce false negatives before production deployment.

## Project Files

- `capstone_model_error_analysis.ipynb` – Complete notebook
- `error_analysis.csv` – Prediction error details
- `feature_importance.csv` – Feature importance results
- `model_comparison.csv` – Model performance comparison
- `tuned_random_forest_model.pkl` – Saved trained model
- `requirements.txt` – Project dependencies

## How to Run

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

   `pip install -r requirements.txt`

4. Open Jupyter Notebook:

   `jupyter notebook`

5. Open `capstone_model_error_analysis.ipynb` and run the cells.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook
- Joblib