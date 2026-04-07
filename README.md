# Credit Card Fraud Detection
### ML Classification System | Python | Scikit-learn | XGBoost

## Problem Statement
Credit card fraud costs the global economy over $30 billion annually.
The core challenge is extreme class imbalance — only 0.17% of transactions
are fraudulent. A naive model predicting everything as legitimate achieves
99.83% accuracy but catches zero fraud.

## Dataset
- Source: Kaggle — Credit Card Fraud Detection
- Size: 284,807 transactions | 492 fraud cases (0.17%)
- Features: 28 PCA-transformed features (V1-V28) + Time + Amount

## Models Used
- Logistic Regression (baseline)
- Random Forest (AP = 0.875)
- XGBoost (AP = 0.867)

## Key Results
| Model | Precision | Recall | F1 | AP Score |
|-------|-----------|--------|----|----------|
| Logistic Regression | 0.13 | 0.90 | 0.23 | 0.734 |
| Random Forest | 0.84 | 0.83 | 0.83 | 0.875 |
| XGBoost | 0.79 | 0.85 | 0.82 | 0.867 |

## Key Finding
Both Random Forest and XGBoost independently identified V14 as
the dominant fraud signal — XGBoost assigned it 70% of total importance.

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, XGBoost, Imbalanced-learn, Matplotlib, Seaborn

## Author
Suman Chandra | 2nd Year B.Tech | IIT Kharagpur
