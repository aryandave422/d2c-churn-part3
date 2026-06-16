# Part 3 – Churn Prediction Model & Model Card

## D2C Customer Churn Intelligence Capstone

---

## Overview

Trains a Gradient Boosting churn classifier and documents it with a full model card. Uses only pre-snapshot features to prevent data leakage.

## Repository Structure

```
churn-part3/
├── data/                    # Raw CSVs
├── outputs/                 # Charts, FP/FN CSVs
├── churn_model.ipynb        # Main modeling notebook
├── train_model.py           # Script version
├── model.pkl                # Saved trained model (joblib)
├── metrics.json             # Test set metrics
├── error_analysis.md        # FP/FN analysis with customer examples
├── model_card.md            # Structured model card
├── requirements.txt
└── README.md
```

## Setup & Run

```bash
pip install -r requirements.txt
python train_model.py
# OR: jupyter notebook churn_model.ipynb
```

## Load Model

```python
import joblib, pandas as pd
model = joblib.load("model.pkl")
FEATURES = ["recency_days","frequency","monetary_value","avg_order_value",
    "return_rate","discount_usage_rate","categories_bought","ticket_count",
    "unresolved_tickets","total_sessions","days_since_last_session",
    "campaign_count","campaign_open_rate","campaign_conversion_rate","tenure_days"]
prob = model.predict_proba(df[FEATURES])[:,1]
```

## Model Performance

| Metric | Score |
|--------|-------|
| ROC-AUC | 0.7485 |
| Precision | 0.5224 |
| Recall | 0.5469 |
| F1-Score | 0.5344 |
| Threshold | 0.30 |
