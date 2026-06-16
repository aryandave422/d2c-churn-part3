# Error Analysis Report
## D2C Churn Prediction Model – Part 3

---

## Overview

At threshold = 0.30 on the test set:
- **True Positives (TP):** 35 — correctly identified churners
- **False Positives (FP):** 32 — active customers wrongly flagged as churners
- **False Negatives (FN):** 29 — churners the model missed
- **True Negatives (TN):** 204 — correctly identified active customers

---

## Business Risk of Each Error Type

### False Positives (Model says "churn" but customer stays)
**Business Risk: MEDIUM**
- Customer receives unnecessary retention offer (discount, call)
- Wastes campaign budget
- If offer is aggressive (large discount), it may erode margin on an already-loyal customer
- **Acceptable at moderate levels** — retention is proactive, not harmful

### False Negatives (Model misses a churner)
**Business Risk: HIGH**
- Customer churns silently — no intervention triggered
- Lost revenue, lost lifetime value
- Harder to win back than to retain
- **Must minimize** — recall is more important than precision in this use case

**This is why we biased threshold to 0.30 (lower than optimal F1 threshold) — to catch more true churners at the cost of some false positives.**

---

## False Positive Examples (Wrongly Flagged as Churning)


### FP Case 1: Customer `CUST00142`
- **Predicted:** Churn | **Actual:** Active
- **Churn Probability:** 0.881
- **Recency:** 356 days | **Frequency:** 2 orders | **Monetary:** ₹60
- **Tickets:** 1 | **Sessions:** 6 | **Return Rate:** 0%
- **Why the model was wrong:** This customer showed high recency and low session activity, which are strong churn signals. However, they remained active. Possibly a seasonal buyer or someone who shops infrequently but with high loyalty.
- **Business action:** Do NOT give large discount — they are active. At most, send a gentle engagement email. Flag for manual review.

### FP Case 2: Customer `CUST00552`
- **Predicted:** Churn | **Actual:** Active
- **Churn Probability:** 0.857
- **Recency:** 276 days | **Frequency:** 1 orders | **Monetary:** ₹133
- **Tickets:** 1 | **Sessions:** 6 | **Return Rate:** 0%
- **Why the model was wrong:** This customer showed high recency and low session activity, which are strong churn signals. However, they remained active. Possibly a seasonal buyer or someone who shops infrequently but with high loyalty.
- **Business action:** Do NOT give large discount — they are active. At most, send a gentle engagement email. Flag for manual review.

### FP Case 3: Customer `CUST00901`
- **Predicted:** Churn | **Actual:** Active
- **Churn Probability:** 0.817
- **Recency:** 480 days | **Frequency:** 3 orders | **Monetary:** ₹349
- **Tickets:** 1 | **Sessions:** 6 | **Return Rate:** 0%
- **Why the model was wrong:** This customer showed high recency and low session activity, which are strong churn signals. However, they remained active. Possibly a seasonal buyer or someone who shops infrequently but with high loyalty.
- **Business action:** Do NOT give large discount — they are active. At most, send a gentle engagement email. Flag for manual review.

### FP Case 4: Customer `CUST01731`
- **Predicted:** Churn | **Actual:** Active
- **Churn Probability:** 0.790
- **Recency:** 358 days | **Frequency:** 1 orders | **Monetary:** ₹67
- **Tickets:** 1 | **Sessions:** 7 | **Return Rate:** 0%
- **Why the model was wrong:** This customer showed high recency and low session activity, which are strong churn signals. However, they remained active. Possibly a seasonal buyer or someone who shops infrequently but with high loyalty.
- **Business action:** Do NOT give large discount — they are active. At most, send a gentle engagement email. Flag for manual review.

### FP Case 5: Customer `CUST01352`
- **Predicted:** Churn | **Actual:** Active
- **Churn Probability:** 0.709
- **Recency:** 444 days | **Frequency:** 1 orders | **Monetary:** ₹129
- **Tickets:** 1 | **Sessions:** 8 | **Return Rate:** 0%
- **Why the model was wrong:** This customer showed high recency and low session activity, which are strong churn signals. However, they remained active. Possibly a seasonal buyer or someone who shops infrequently but with high loyalty.
- **Business action:** Do NOT give large discount — they are active. At most, send a gentle engagement email. Flag for manual review.

---

## False Negative Examples (Missed Churners)

### FN Case 1: Customer `CUST00872`
- **Predicted:** Active | **Actual:** Churned
- **Churn Probability:** 0.018
- **Recency:** 45 days | **Frequency:** 11 orders | **Monetary:** ₹998
- **Tickets:** 3 | **Sessions:** 30 | **Return Rate:** 27%
- **Why the model was wrong:** Despite churning, this customer's recency and activity metrics looked normal close to snapshot date. The churn may have been triggered by an external factor (competitor offer, product issue) not captured in the feature set.
- **Business risk:** HIGH — this customer left without any intervention. We lost the chance to retain them.
- **Recommendation:** Add behavioral velocity features (rate of change in sessions/orders over last 30 days) to catch these edge cases.

### FN Case 2: Customer `CUST01505`
- **Predicted:** Active | **Actual:** Churned
- **Churn Probability:** 0.019
- **Recency:** 51 days | **Frequency:** 6 orders | **Monetary:** ₹689
- **Tickets:** 3 | **Sessions:** 22 | **Return Rate:** 17%
- **Why the model was wrong:** Despite churning, this customer's recency and activity metrics looked normal close to snapshot date. The churn may have been triggered by an external factor (competitor offer, product issue) not captured in the feature set.
- **Business risk:** HIGH — this customer left without any intervention. We lost the chance to retain them.
- **Recommendation:** Add behavioral velocity features (rate of change in sessions/orders over last 30 days) to catch these edge cases.

### FN Case 3: Customer `CUST01156`
- **Predicted:** Active | **Actual:** Churned
- **Churn Probability:** 0.020
- **Recency:** 27 days | **Frequency:** 9 orders | **Monetary:** ₹1,053
- **Tickets:** 1 | **Sessions:** 23 | **Return Rate:** 11%
- **Why the model was wrong:** Despite churning, this customer's recency and activity metrics looked normal close to snapshot date. The churn may have been triggered by an external factor (competitor offer, product issue) not captured in the feature set.
- **Business risk:** HIGH — this customer left without any intervention. We lost the chance to retain them.
- **Recommendation:** Add behavioral velocity features (rate of change in sessions/orders over last 30 days) to catch these edge cases.

### FN Case 4: Customer `CUST00186`
- **Predicted:** Active | **Actual:** Churned
- **Churn Probability:** 0.027
- **Recency:** 12 days | **Frequency:** 2 orders | **Monetary:** ₹370
- **Tickets:** 1 | **Sessions:** 13 | **Return Rate:** 50%
- **Why the model was wrong:** Despite churning, this customer's recency and activity metrics looked normal close to snapshot date. The churn may have been triggered by an external factor (competitor offer, product issue) not captured in the feature set.
- **Business risk:** HIGH — this customer left without any intervention. We lost the chance to retain them.
- **Recommendation:** Add behavioral velocity features (rate of change in sessions/orders over last 30 days) to catch these edge cases.

### FN Case 5: Customer `CUST01602`
- **Predicted:** Active | **Actual:** Churned
- **Churn Probability:** 0.030
- **Recency:** 22 days | **Frequency:** 14 orders | **Monetary:** ₹1,711
- **Tickets:** 2 | **Sessions:** 39 | **Return Rate:** 14%
- **Why the model was wrong:** Despite churning, this customer's recency and activity metrics looked normal close to snapshot date. The churn may have been triggered by an external factor (competitor offer, product issue) not captured in the feature set.
- **Business risk:** HIGH — this customer left without any intervention. We lost the chance to retain them.
- **Recommendation:** Add behavioral velocity features (rate of change in sessions/orders over last 30 days) to catch these edge cases.

---

## Recommendations to Reduce Errors

1. **Reduce FN rate further:** Lower threshold to 0.25 if CS team has capacity to handle more cases
2. **Add velocity features:** Rate of change in recency/sessions over last 30d is a stronger signal than absolute values
3. **Add qualitative signals:** Sentiment from support tickets (not just count) would help
4. **Retrain quarterly:** Customer behaviour shifts seasonally — a model trained in June may degrade by December
5. **Monitor score drift:** If average predicted churn probability increases without a real-world churn increase, the model needs retraining

---

## Summary

| Error Type | Count | Business Cost | Priority |
|------------|-------|--------------|----------|
| False Negatives | 29 | HIGH (missed churners) | Reduce first |
| False Positives | 32 | MEDIUM (wasted spend) | Monitor |
| True Positives | 35 | POSITIVE | Maximize |
| True Negatives | 204 | POSITIVE | Maintain |
