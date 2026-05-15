# Credit Risk Modelling — Predictive Default Classification

## Overview
End-to-end machine learning pipeline built on a 2.2 million-record 
real-world financial dataset (LendingClub) to predict loan default risk.

## Business Problem
Credit institutions need to identify high-risk borrowers before 
approving loans. This project builds a classification model that 
predicts the probability of default using borrower financial history.

## Technical Approach
- Extracted a stratified 50,000-record sample from 2.2M records
- Applied feature engineering, outlier capping, log transformations
- Identified and removed data leakage to ensure model validity
- Addressed severe class imbalance using class-weight balancing
- Benchmarked five classification models

## Models Evaluated
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM

## Results
| Model | ROC AUC | Notes |
|---|---|---|
| Random Forest | 0.6977 | Selected as optimal solution |
| XGBoost | 0.6834 | Strong but lower recall |
| LightGBM | 0.6801 | Fast training, similar performance |

Random Forest selected based on balanced performance across 
default and non-default classes — optimising for business 
impact rather than raw accuracy.

## Tools and Libraries
- Python, Pandas, NumPy
- Scikit-learn, XGBoost, LightGBM
- Matplotlib, Seaborn
- Jupyter Notebook

## Key Findings
- Class imbalance (93% non-default) required careful handling
- Data leakage identified and removed mid-pipeline
- Feature engineering significantly improved model performance
- Final model translates technical outputs into actionable 
  credit risk recommendations

## Files
- LoanDefaultPrediction.ipynb — Full pipeline notebook

## Author
Akshaya Ramprasad | MSc Information Systems, UCD 2025# credit-risk-prediction
