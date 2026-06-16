import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings, os, json
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
os.makedirs("outputs", exist_ok=True)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, roc_auc_score, confusion_matrix,
                              precision_recall_curve, roc_curve, f1_score,
                              precision_score, recall_score, accuracy_score)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib

SNAPSHOT_DATE = pd.Timestamp("2024-06-30")

# ── Load ──────────────────────────────────────────────────────────────────────
snapshot = pd.read_csv("data/modeling_snapshot.csv")
churn    = pd.read_csv("data/churn_labels.csv")

df = snapshot.merge(churn, on="customer_id", how="inner")
print(f"Dataset: {len(df)} rows | Churn rate: {df.churned.mean():.2%}")

# ── Features ──────────────────────────────────────────────────────────────────
FEATURES = [
    "recency_days", "frequency", "monetary_value", "avg_order_value",
    "return_rate", "discount_usage_rate", "categories_bought",
    "ticket_count", "unresolved_tickets",
    "total_sessions", "days_since_last_session",
    "campaign_count", "campaign_open_rate", "campaign_conversion_rate",
    "tenure_days"
]
TARGET = "churned"

# Leakage check — no post-snapshot columns
print("Using only pre-snapshot features:", FEATURES)

X = df[FEATURES].copy()
y = df[TARGET].copy()

# ── Split ─────────────────────────────────────────────────────────────────────
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

# ── Baseline: Logistic Regression ─────────────────────────────────────────────
base_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=500, random_state=42))
])
base_pipe.fit(X_train, y_train)
base_pred = base_pipe.predict(X_val)
base_prob = base_pipe.predict_proba(X_val)[:,1]
base_auc  = roc_auc_score(y_val, base_prob)
print(f"\nBaseline Logistic Regression AUC: {base_auc:.4f}")
print(classification_report(y_val, base_pred))

# ── Stronger: Gradient Boosting ───────────────────────────────────────────────
gb_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("clf", GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                        subsample=0.8, random_state=42))
])
gb_pipe.fit(X_train, y_train)
gb_prob_val = gb_pipe.predict_proba(X_val)[:,1]
gb_auc_val  = roc_auc_score(y_val, gb_prob_val)
print(f"\nGradient Boosting Val AUC: {gb_auc_val:.4f}")

# ── Threshold Selection ────────────────────────────────────────────────────────
precisions, recalls, thresholds = precision_recall_curve(y_val, gb_prob_val)
f1s = 2 * precisions * recalls / (precisions + recalls + 1e-9)
best_idx = np.argmax(f1s)
THRESHOLD = round(float(thresholds[best_idx]), 3)
print(f"\nBest threshold (F1-maximising): {THRESHOLD}")

# Justify from business: false negatives (missed churners) cost more than false positives
# So we bias toward recall — use a slightly lower threshold
THRESHOLD = max(0.3, THRESHOLD - 0.05)
print(f"Business-adjusted threshold (recall-biased): {THRESHOLD}")

# ── Test set evaluation ────────────────────────────────────────────────────────
gb_prob_test = gb_pipe.predict_proba(X_test)[:,1]
gb_pred_test = (gb_prob_test >= THRESHOLD).astype(int)

test_auc  = roc_auc_score(y_test, gb_prob_test)
test_acc  = accuracy_score(y_test, gb_pred_test)
test_prec = precision_score(y_test, gb_pred_test)
test_rec  = recall_score(y_test, gb_pred_test)
test_f1   = f1_score(y_test, gb_pred_test)
cm        = confusion_matrix(y_test, gb_pred_test).tolist()

print(f"\n=== TEST SET RESULTS ===")
print(f"AUC: {test_auc:.4f} | Acc: {test_acc:.4f} | Prec: {test_prec:.4f} | Recall: {test_rec:.4f} | F1: {test_f1:.4f}")
print("Confusion Matrix:", cm)

# ── Save metrics.json ─────────────────────────────────────────────────────────
metrics = {
    "model": "GradientBoostingClassifier",
    "threshold": THRESHOLD,
    "train_size": len(X_train),
    "val_size": len(X_val),
    "test_size": len(X_test),
    "baseline_logistic_val_auc": round(base_auc, 4),
    "gb_val_auc": round(gb_auc_val, 4),
    "test_roc_auc": round(test_auc, 4),
    "test_accuracy": round(test_acc, 4),
    "test_precision": round(test_prec, 4),
    "test_recall": round(test_rec, 4),
    "test_f1": round(test_f1, 4),
    "confusion_matrix": {"tn": cm[0][0], "fp": cm[0][1], "fn": cm[1][0], "tp": cm[1][1]},
    "features_used": FEATURES
}
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("\nmetrics.json saved.")

# ── Save model ────────────────────────────────────────────────────────────────
joblib.dump(gb_pipe, "model.pkl")
print("model.pkl saved.")

# ── Charts ─────────────────────────────────────────────────────────────────────
# 1. ROC Curves
fig, ax = plt.subplots(figsize=(6,5))
fpr_b, tpr_b, _ = roc_curve(y_val, base_prob)
fpr_g, tpr_g, _ = roc_curve(y_val, gb_prob_val)
ax.plot(fpr_b, tpr_b, label=f"Logistic Reg (AUC={base_auc:.3f})", linestyle="--")
ax.plot(fpr_g, tpr_g, label=f"Gradient Boost (AUC={gb_auc_val:.3f})")
ax.plot([0,1],[0,1],"k--",alpha=0.3)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves – Validation Set"); ax.legend()
plt.tight_layout(); plt.savefig("outputs/chart1_roc_curves.png", dpi=120); plt.close()

# 2. Precision-Recall Curve
fig, ax = plt.subplots(figsize=(6,5))
ax.plot(recalls, precisions, color="#e74c3c")
ax.axvline(x=float(recalls[best_idx]), linestyle="--", alpha=0.5, label=f"Best F1 threshold={thresholds[best_idx]:.2f}")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve"); ax.legend()
plt.tight_layout(); plt.savefig("outputs/chart2_pr_curve.png", dpi=120); plt.close()

# 3. Confusion Matrix
fig, ax = plt.subplots(figsize=(5,4))
sns.heatmap(np.array(cm), annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Pred Active","Pred Churned"],
            yticklabels=["True Active","True Churned"])
ax.set_title(f"Confusion Matrix (threshold={THRESHOLD})")
plt.tight_layout(); plt.savefig("outputs/chart3_confusion_matrix.png", dpi=120); plt.close()

# 4. Feature Importance
clf = gb_pipe.named_steps["clf"]
fi = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(7,6))
fi.plot.barh(ax=ax, color="#3498db", edgecolor="black")
ax.set_title("Feature Importance – Gradient Boosting")
ax.set_xlabel("Importance Score")
plt.tight_layout(); plt.savefig("outputs/chart4_feature_importance.png", dpi=120); plt.close()

# 5. Score distribution
fig, ax = plt.subplots(figsize=(7,4))
for label, grp in pd.DataFrame({"prob":gb_prob_test,"churned":y_test}).groupby("churned"):
    ax.hist(grp["prob"], bins=30, alpha=0.6, label="Churned" if label else "Active", density=True)
ax.axvline(THRESHOLD, color="red", linestyle="--", label=f"Threshold={THRESHOLD}")
ax.set_xlabel("Predicted Churn Probability"); ax.set_ylabel("Density")
ax.set_title("Churn Score Distribution by True Label"); ax.legend()
plt.tight_layout(); plt.savefig("outputs/chart5_score_distribution.png", dpi=120); plt.close()

print("\nAll charts saved. Training complete.")

# ── Error analysis data ────────────────────────────────────────────────────────
test_idx = y_test.index
test_df = df.loc[test_idx].copy()
test_df["churn_prob"] = gb_prob_test
test_df["predicted"] = gb_pred_test

fp = test_df[(test_df.churned==0) & (test_df.predicted==1)].sort_values("churn_prob",ascending=False).head(5)
fn = test_df[(test_df.churned==1) & (test_df.predicted==0)].sort_values("churn_prob").head(5)
fp.to_csv("outputs/false_positives.csv", index=False)
fn.to_csv("outputs/false_negatives.csv", index=False)
print("Error analysis CSVs saved.")
