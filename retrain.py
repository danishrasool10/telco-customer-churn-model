# retrain.py — run from project root: python retrain.py
import pandas as pd
import joblib
import json
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score, f1_score

from src.calibration import fit_calibration
from src.data_cleaning import clean_dataset, engineer_ratio_features, engineer_risky_segment

# ---- Load and clean ----
df_raw = pd.read_csv("data/test_datafile.csv")
df_clean = clean_dataset(df_raw.copy())
df_clean = engineer_ratio_features(df_clean)
df_clean = engineer_risky_segment(df_clean)

# ---- Imputation stats ----
imputation_stats = {
    'age_mean': df_clean['age'].mean(),
    'tenure_months_median': df_clean['tenure_months'].median(),
    'monthly_charges_median': df_clean['monthly_charges'].median(),
    'total_charges_median': df_clean['total_charges'].median(),
    'avg_monthly_gb_used_median': df_clean['avg_monthly_gb_used'].median(),
    'num_support_tickets_mean': df_clean['num_support_tickets'].mean(),
    'avg_monthly_minutes_mean': df_clean['avg_monthly_minutes'].mean(),
    'satisfaction_score_median': df_clean['satisfaction_score'].median(),
    'payment_method_mode': df_clean['payment_method'].mode()[0],
}

# ---- Features ----
numeric_features = [
    'age', 'tenure_months', 'monthly_charges', 'total_charges',
    'avg_monthly_gb_used', 'num_support_tickets', 'avg_monthly_minutes',
    'satisfaction_score', 'num_additional_services',
    'tickets_per_tenure', 'risky_segment'
]
categorical_features = [
    'gender', 'contract_type', 'internet_service',
    'phone_service', 'payment_method'
]
TARGET = 'churned'
ID_COL = 'customer_id'

X = df_clean.drop(columns=[TARGET, ID_COL])
y = df_clean[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ---- Preprocessor ----
preprocessor = ColumnTransformer(transformers=[
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]), numeric_features),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(drop='first', handle_unknown='ignore'))
    ]), categorical_features),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

# ---- XGBoost ----
xgb_pipeline = Pipeline([
    ('prep', preprocessor),
    ('model', XGBClassifier(
        scale_pos_weight=pos_weight,
        eval_metric='logloss',
        random_state=42
    ))
])

xgb_params = {
    'model__n_estimators': [100, 200],
    'model__max_depth': [3, 5, 7],
    'model__learning_rate': [0.01, 0.1, 0.2]
}

xgb_search = GridSearchCV(xgb_pipeline, xgb_params, cv=cv, scoring='roc_auc', n_jobs=-1)
xgb_search.fit(X_train, y_train)
best_xgb = xgb_search.best_estimator_
print("XGBoost CV ROC-AUC:", xgb_search.best_score_)

# ---- Verify encoder categories ----
encoder = best_xgb.named_steps['prep'].named_transformers_['cat'].named_steps['encoder']
print("payment_method categories:", encoder.categories_[4])

# ---- Test metrics ----
y_proba = best_xgb.predict_proba(X_test)[:, 1]
y_pred = best_xgb.predict(X_test)
metrics = {
    "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    "pr_auc": round(average_precision_score(y_test, y_proba), 4),
    "accuracy": round(accuracy_score(y_test, y_pred), 4),
    "precision": round(precision_score(y_test, y_pred), 4),
    "recall": round(recall_score(y_test, y_pred), 4),
    "f1": round(f1_score(y_test, y_pred), 4),
}
print("Test metrics:", metrics)

# ---- Export ----
import shap, os
os.makedirs("models", exist_ok=True)

explainer = shap.TreeExplainer(best_xgb.named_steps['model'])
joblib.dump(best_xgb, "models/churn_model.pkl")
joblib.dump(imputation_stats, "models/imputation_stats.pkl")
joblib.dump(explainer, "models/shap_explainer.pkl")

with open("models/calibration.json", "w") as f:
    json.dump(fit_calibration(best_xgb, X_train, y_train), f, indent=2)

feature_metadata = {
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "target": TARGET,
    "id_column": ID_COL,
    "risk_tier_thresholds": {"high": 0.622, "medium": 0.519},
    "engineered_features": {
        "tickets_per_tenure": "num_support_tickets / (tenure_months + 1)",
        "risky_segment": "(contract_type == 'Month-to-month') * (satisfaction_score <= 5)"
    },
    "model_type": "XGBoost",
    "test_set_metrics": metrics
}
with open("models/feature_metadata.json", "w") as f:
    json.dump(feature_metadata, f, indent=2)

print("Export complete. Models saved to models/")