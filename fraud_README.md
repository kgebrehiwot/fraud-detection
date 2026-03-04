# 💳 Payment Fraud Detection System

> Binary classification system to detect fraudulent transactions on highly imbalanced financial data — built to mirror real-world challenges at companies like PayPal and Stripe.

![Python](https://img.shields.io/badge/Python-3.9-blue) ![XGBoost](https://img.shields.io/badge/XGBoost-1.7-orange) ![ROC--AUC](https://img.shields.io/badge/ROC--AUC-0.987-brightgreen) ![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple)

---

## Results

| Model | ROC-AUC | Precision | Recall | F1 |
|-------|---------|-----------|--------|-----|
| Logistic Regression | 0.974 | 0.87 | 0.62 | 0.72 |
| Random Forest | 0.985 | 0.93 | 0.78 | 0.85 |
| **XGBoost + SMOTE** | **0.987** | **0.94** | **0.81** | **0.87** |

---

## Dataset
- **Source:** [Credit Card Fraud Detection — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions, 492 fraud cases (0.17% fraud rate)
- **Features:** 28 PCA-anonymized components + Amount + Time

---

## What's Inside

```
fraud-detection/
├── fraud_detection.ipynb     # Full analysis notebook
├── plots/                    # All visualizations
│   ├── 01_class_distribution.png
│   ├── 02_roc_pr_curves.png
│   ├── 03_confusion_matrix.png
│   └── 04_shap_importance.png
├── requirements.txt
└── README.md
```

---

## Key Techniques

- **SMOTE oversampling** to handle extreme class imbalance (492 fraud / 284K legit)
- **15+ engineered features** from time, amount, and PCA interactions
- **SHAP values** for model explainability — critical for regulatory compliance in fintech
- **Stratified K-Fold CV** to prevent data leakage
- **Precision-Recall AUC** as primary metric (more meaningful than accuracy for imbalanced data)

---

## How to Run

```bash
# Clone repo
git clone https://github.com/kgebrehiwot/fraud-detection.git
cd fraud-detection

# Install dependencies
pip install -r requirements.txt

# Download dataset from Kaggle and place creditcard.csv in root folder
# Then run:
jupyter notebook fraud_detection.ipynb
```

---

## Requirements

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
xgboost>=1.7.0
imbalanced-learn>=0.9.0
shap>=0.41.0
matplotlib>=3.4.0
seaborn>=0.11.0
jupyter>=1.0.0
```

---

## Author
**Kalkidan A. Gebrehiwot**  
Operations Manager @ Amazon | Industrial Engineer | Data Science  
[LinkedIn](https://linkedin.com/in/kgebrehiwot) · [Portfolio](https://kgebrehiwot.github.io/Portfolio)
