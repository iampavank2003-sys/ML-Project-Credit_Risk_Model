# Credit Risk Model: Lauki Finance

A credit risk model that predicts the probability that a loan applicant will default. It turns that probability into a credit score (300–900) and a rating (Poor / Average / Good / Excellent). The model is served through a Streamlit web app.

**Live demo:** https://ml-project-credit-risk-model-bypk.streamlit.app/

## Model

- **Data:** three joined sources (customers, loans and credit bureau data), about 50,000 loans, with a class imbalance of roughly 9% defaults.
- **Feature engineering:** loan-to-income ratio, delinquency ratio and average days-past-due per delinquency. Features were selected with VIF (multicollinearity) and WOE/IV (information value).
- **Models compared:** Logistic Regression, Random Forest and XGBoost. Class imbalance was handled with random under-sampling and SMOTE-Tomek, and hyperparameters were tuned with RandomizedSearchCV and Optuna.
- **Final model:** Logistic Regression (SMOTE-Tomek + Optuna), chosen for its interpretability.

| Metric (test set) | Value |
|---|---|
| ROC-AUC | 0.98 |
| Gini coefficient | 0.97 |
| KS statistic | 86% (2nd decile) |
| Recall on defaults | 94% |
| Defaults captured in top 2 deciles | 98.6% |

## Project structure

```
app/
  main.py                # Streamlit UI
  prediction_helper.py   # feature preparation, scoring, credit score & rating
  artifacts/model_data.joblib
artifacts/model_data.joblib   # model exported from the notebook
dataset/                 # customers.csv, loans.csv, bureau_data.csv
credit_risk_model_codebasics.ipynb   # EDA, feature engineering, training, evaluation
requirements.txt
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app/main.py
```

Python 3.11 or 3.12 is recommended (the model was trained with scikit-learn 1.3).
