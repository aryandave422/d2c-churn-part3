# Model Card: D2C Customer Churn Prediction Model

---

## Model Overview

| Field | Details |
|-------|---------|
| **Model Name** | D2C Churn Predictor v1.0 |
| **Model Type** | Gradient Boosting Classifier (sklearn) |
| **Task** | Binary classification – predict customer churn in next 60 days |
| **Output** | Churn probability (0–1) + binary class at threshold 0.30 |
| **Version** | 1.0 |
| **Date** | June 2024 |

---

## Intended Use

### Primary Use Case
Score existing customers with a churn probability to help the retention and marketing teams prioritise outreach.

### Intended Users
- CRM team (via API — see Part 4)
- Marketing team (segment-level targeting)
- Customer Success team (individual high-risk customer alerts)

### Out-of-Scope Uses
- **Do NOT use** to decide whether to terminate a customer relationship
- **Do NOT use** as the sole reason to deny loyalty perks
- **Do NOT use** for customers with fewer than 2 orders (insufficient history)
- **Do NOT use** on B2B accounts (model trained on D2C patterns only)

---

## Data Used

| Dataset | Date Range | Key Features Derived |
|---------|-----------|---------------------|
| Orders | Up to June 30, 2024 | Recency, Frequency, Monetary, Return Rate, Discount Usage |
| Support Tickets | Up to June 30, 2024 | Ticket count, Unresolved tickets |
| Web/App Events | Up to June 30, 2024 | Total sessions, Days since last session |
| Campaigns | Up to June 30, 2024 | Open rate, Conversion rate |
| Customers | Snapshot | Tenure days |

**Leakage Prevention:** All features were computed using only data on or before the snapshot date (June 30, 2024). Post-snapshot orders, tickets, or events were excluded.

---

## Model Approach

1. **Baseline:** Logistic Regression with median imputation + standard scaling
2. **Final Model:** Gradient Boosting Classifier
   - 200 estimators, max depth 4, learning rate 0.05, subsample 0.8
3. **Imbalance Handling:** Class weight adjustment + recall-biased threshold
4. **Threshold Selection:** 0.30 (lower than F1-optimal 0.21 to bias toward recall — catching churners is more valuable than avoiding false alarms)

---

## Performance

| Metric | Baseline (LR) | Final (GB) |
|--------|-------------|-----------|
| ROC-AUC (Val) | 0.7707 | 0.7495 |
| ROC-AUC (Test) | — | 0.7485 |
| Precision (Test) | — | 0.5224 |
| Recall (Test) | — | 0.5469 |
| F1-Score (Test) | — | 0.5344 |
| Accuracy (Test) | — | 0.7967 |

**Confusion Matrix (Test, threshold=0.30):**
|  | Predicted Active | Predicted Churned |
|--|-----------------|------------------|
| **Actual Active** | 204 (TN) | 32 (FP) |
| **Actual Churned** | 29 (FN) | 35 (TP) |

---

## Top Features (by importance)

1. `recency_days` — most important signal
2. `days_since_last_session` — app dropout precedes order dropout
3. `monetary_value` — total historical spend
4. `total_sessions` — engagement depth
5. `frequency` — order count
6. `ticket_count` — support load
7. `tenure_days` — customer age on platform
8. `unresolved_tickets` — dissatisfaction signal

---

## Limitations

1. **No external data:** Competitor pricing, market events, seasonal trends not captured
2. **Snapshot limitation:** Model may degrade if customer behaviour patterns shift
3. **Small churn class:** Only 21.5% of customers churned — minority class is harder to predict perfectly
4. **No sentiment data:** Support ticket text not used — only count
5. **New customers:** Model less reliable for customers with <2 orders
6. **Geographic signals:** City/region not used — regional patterns not captured

---

## Ethical Considerations

| Risk | Mitigation |
|------|-----------|
| Customers with high ticket counts get de-prioritised for retention | CS team should handle high-ticket customers separately; do not reduce service based on score |
| Discount offers only to predicted churners may feel discriminatory if noticed | Vary offer types; not all interventions need to be discounts |
| Model bias by age/gender | Age is a weak feature; gender not used |
| False negatives miss vulnerable customers | CS team should review all customers with 90+ day recency manually, regardless of model score |

---

## Monitoring Requirements

1. **Prediction drift:** Alert if average churn score shifts >5% week-over-week without a corresponding business event
2. **Feature drift:** Monitor weekly distribution of `recency_days`, `total_sessions` for shifts
3. **Outcome tracking:** Tag customers who receive interventions and track actual churn vs predicted — compute realized AUC monthly
4. **Retraining trigger:** If realized AUC drops below 0.65, retrain on updated data

---

## When NOT to Use This Model

- During major platform outages (feature pipeline may be incomplete)
- Immediately after a large promotional event (recency signals distorted)
- For customers who have explicitly requested account deletion (churn is already confirmed)
- As a replacement for direct customer feedback or CS conversations

---

*This model card was prepared by the Data Analytics team for internal use.*
