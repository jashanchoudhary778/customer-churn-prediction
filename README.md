# Customer Churn Prediction

A machine learning project to predict whether a telecom customer will churn (leave the service) using Logistic Regression and Random Forest. Built to compare two classification approaches on a real-world business problem.

---

## Problem Statement

Customer churn is a major challenge for telecom companies. Acquiring a new customer costs significantly more than retaining an existing one. By predicting which customers are likely to leave, companies can take proactive action to retain them.

---

## Dataset

- **Source:** [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 customers
- **Target:** `Churn` — Yes (1) or No (0)
- **Features:** 20 — tenure, monthly charges, contract type, internet service, payment method, etc.

---

## Approach

### Preprocessing
- Converted `TotalCharges` to numeric (was stored as string), dropped 11 rows with null values
- Dropped `customerID` — not a useful feature
- Encoded `Churn` column: Yes → 1, No → 0
- Applied `LabelEncoder` to all remaining categorical columns
- 80/20 train-test split
- Applied `StandardScaler` (fit on train, transform on test)

### EDA
- Churn distribution — dataset is moderately imbalanced (~26% churn)
- Tenure vs Churn — churned customers have significantly lower tenure
- Monthly Charges vs Churn — churned customers tend to have higher monthly charges

### Models
- **Logistic Regression** — baseline linear model (`max_iter=1000`)
- **Random Forest** — ensemble model (`n_estimators=100`)

---

## Results

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 78.5% | — |
| Random Forest | 79.0% | 0.814 |

**Confusion Matrix — Random Forest:**
```
[[932  101]
 [194  180]]
```

- Correctly identified **180 churners** out of 374
- **932** non-churners correctly retained
- ROC-AUC of **0.814** — model has strong discriminative ability

### Key Insight
Random Forest marginally outperforms Logistic Regression on accuracy, but the ROC-AUC of 0.814 shows the model is genuinely learning to separate churners from non-churners — not just predicting the majority class.

---

## Tech Stack

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn

---

## How to Run

```bash
git clone https://github.com/jashanchoudhary778/customer-churn-prediction
cd customer-churn-prediction
pip install -r requirements.txt
jupyter notebook churn.ipynb
```

> Download the dataset from Kaggle and place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the root folder before running.

---

## What I Learned

- Comparing two models (Logistic Regression vs Random Forest) on the same problem
- Why accuracy alone is not enough — ROC-AUC gives a better picture on imbalanced data
- How tenure and monthly charges are strong signals for churn prediction
- Importance of scaling before Logistic Regression vs tree-based models
