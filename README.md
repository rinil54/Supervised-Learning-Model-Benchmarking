# Supervised Learning Model Benchmarking

## Overview
This project benchmarks multiple classification models on a credit risk dataset to identify the best-performing model for predicting default risk.

## Dataset
UCI Credit Card Dataset (30,000 records)

## Models Used
- Logistic Regression
- SVM
- Decision Tree
- Random Forest
- Neural Network

## Approach
- Data preprocessing & scaling
- Model training & cross-validation
- Hyperparameter tuning (GridSearchCV)

## Results
- Best Model: Random Forest
- Accuracy: ~91%
- Evaluated using Precision, Recall, F1-score

## Outputs
- metrics.csv (model comparison)
- best_model.pkl (final model)

## Business Impact
Helps financial institutions identify high-risk customers and reduce credit defaults.