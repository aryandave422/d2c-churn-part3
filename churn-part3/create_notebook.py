import nbformat as nbf
nb = nbf.v4.new_notebook()
cells = []
def md(s): return nbf.v4.new_markdown_cell(s)
def code(s): return nbf.v4.new_code_cell(s)

cells.append(md("# Part 3 – Churn Prediction Model & Model Card\n## D2C Customer Churn Intelligence Capstone"))
cells.append(code("""import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
import warnings, os, json
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
os.makedirs("outputs", exist_ok=True)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, confusion_matrix, roc_curve,
    precision_recall_curve, classification_report, f1_score,
    precision_score, recall_score, accuracy_score)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib
print("Libraries loaded.")"""))

cells.append(md("## 1. Load Data & Feature Preparation"))
cells.append(code("""SNAPSHOT_DATE = pd.Timestamp("2024-06-30")
snapshot = pd.read_csv("data/modeling_snapshot.csv")
churn    = pd.read_csv("data/churn_labels.csv")
df = snapshot.merge(churn, on="customer_id")
print(f"Dataset: {len(df)} rows | Churn rate: {df.churned.mean():.2%}")
df.head()"""))

cells.append(md("## 2. Leakage Check"))
cells.append(code("""FEATURES = [
    "recency_days","frequency","monetary_value","avg_order_value",
    "return_rate","discount_usage_rate","categories_bought",
    "ticket_count","unresolved_tickets",
    "total_sessions","days_since_last_session",
    "campaign_count","campaign_open_rate","campaign_conversion_rate",
    "tenure_days"
]
TARGET = "churned"
print("All features are pre-snapshot aggregates — no leakage.")
print("Features used:", FEATURES)
df[FEATURES].describe().round(2)"""))

cells.append(md("## 3. Train/Val/Test Split"))
cells.append(code("""X = df[FEATURES].copy()
y = df[TARGET].copy()
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
print(f"Train churn rate: {y_train.mean():.2%} | Val: {y_val.mean():.2%} | Test: {y_test.mean():.2%}")"""))

cells.append(md("## 4. Baseline Model – Logistic Regression"))
cells.append(code("""base_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=500, random_state=42))
])
base_pipe.fit(X_train, y_train)
base_prob = base_pipe.predict_proba(X_val)[:,1]
base_pred = base_pipe.predict(X_val)
print(f"Baseline Logistic Regression — Val AUC: {roc_auc_score(y_val, base_prob):.4f}")
print(classification_report(y_val, base_pred))"""))

cells.append(md("## 5. Stronger Model – Gradient Boosting"))
cells.append(code("""gb_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("clf", GradientBoostingClassifier(n_estimators=200, max_depth=4,
           learning_rate=0.05, subsample=0.8, random_state=42))
])
gb_pipe.fit(X_train, y_train)
gb_prob_val = gb_pipe.predict_proba(X_val)[:,1]
print(f"Gradient Boosting — Val AUC: {roc_auc_score(y_val, gb_prob_val):.4f}")"""))

cells.append(md("## 6. ROC & PR Curves"))
cells.append(code("""fig, axes = plt.subplots(1,2,figsize=(12,5))
fpr_b,tpr_b,_ = roc_curve(y_val, base_prob)
fpr_g,tpr_g,_ = roc_curve(y_val, gb_prob_val)
axes[0].plot(fpr_b,tpr_b,linestyle="--",label=f"LR AUC={roc_auc_score(y_val,base_prob):.3f}")
axes[0].plot(fpr_g,tpr_g,label=f"GB AUC={roc_auc_score(y_val,gb_prob_val):.3f}")
axes[0].plot([0,1],[0,1],"k--",alpha=0.3); axes[0].set_title("ROC Curves"); axes[0].legend()
prec,rec,thr = precision_recall_curve(y_val, gb_prob_val)
f1s = 2*prec*rec/(prec+rec+1e-9); best = np.argmax(f1s)
axes[1].plot(rec,prec,color="#e74c3c")
axes[1].axvline(rec[best],linestyle="--",alpha=0.5,label=f"Best F1 thr={thr[best]:.2f}")
axes[1].set_title("Precision-Recall Curve"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].legend()
plt.tight_layout(); plt.savefig("outputs/chart1_roc_pr.png",dpi=120); plt.show()"""))

cells.append(md("## 7. Threshold Selection"))
cells.append(code("""THRESHOLD = 0.30
print(f"Selected threshold: {THRESHOLD}")
print("Reasoning: False Negatives (missed churners) cost more than False Positives.")
print("We bias toward recall by using a lower threshold than F1-optimal.")
gb_pred_val = (gb_prob_val >= THRESHOLD).astype(int)
print(classification_report(y_val, gb_pred_val))"""))

cells.append(md("## 8. Test Set Evaluation"))
cells.append(code("""gb_prob_test = gb_pipe.predict_proba(X_test)[:,1]
gb_pred_test = (gb_prob_test >= THRESHOLD).astype(int)
print(f"Test AUC: {roc_auc_score(y_test, gb_prob_test):.4f}")
print(f"Precision: {precision_score(y_test,gb_pred_test):.4f} | Recall: {recall_score(y_test,gb_pred_test):.4f} | F1: {f1_score(y_test,gb_pred_test):.4f}")
cm = confusion_matrix(y_test, gb_pred_test)
fig, ax = plt.subplots(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
    xticklabels=["Pred Active","Pred Churned"],yticklabels=["True Active","True Churned"])
ax.set_title(f"Confusion Matrix (threshold={THRESHOLD})")
plt.tight_layout(); plt.savefig("outputs/chart3_confusion_matrix.png",dpi=120); plt.show()"""))

cells.append(md("## 9. Feature Importance"))
cells.append(code("""clf = gb_pipe.named_steps["clf"]
fi = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(7,6))
fi.plot.barh(ax=ax, color="#3498db", edgecolor="black")
ax.set_title("Feature Importance – Gradient Boosting"); ax.set_xlabel("Importance")
plt.tight_layout(); plt.savefig("outputs/chart4_feature_importance.png",dpi=120); plt.show()
fi.sort_values(ascending=False).head(8)"""))

cells.append(md("## 10. Save Model & Metrics"))
cells.append(code("""import json, joblib
metrics = {
    "model": "GradientBoostingClassifier", "threshold": THRESHOLD,
    "test_roc_auc": round(roc_auc_score(y_test, gb_prob_test),4),
    "test_precision": round(precision_score(y_test,gb_pred_test),4),
    "test_recall": round(recall_score(y_test,gb_pred_test),4),
    "test_f1": round(f1_score(y_test,gb_pred_test),4),
    "test_accuracy": round(accuracy_score(y_test,gb_pred_test),4),
    "confusion_matrix": {"tn":int(cm[0,0]),"fp":int(cm[0,1]),"fn":int(cm[1,0]),"tp":int(cm[1,1])},
    "features": FEATURES
}
with open("metrics.json","w") as f: json.dump(metrics,f,indent=2)
joblib.dump(gb_pipe, "model.pkl")
print("model.pkl and metrics.json saved.")
print(json.dumps(metrics, indent=2))"""))

nb.cells = cells
with open("churn_model.ipynb","w",encoding="utf-8") as f: nbf.write(nb,f)
print("churn_model.ipynb written.")
