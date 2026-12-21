"""
The classifier is trained with class weighting, so its raw score overstates the
chance of churn. This fits a Platt (sigmoid) correction on out-of-fold
predictions from the training split, so that 0.30 means about 30% churn.
Needed to weigh an offer's cost against what it might save.

Run from project root: python -m src.calibration
"""
import json
import math
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src.data_cleaning import clean_dataset, engineer_ratio_features, engineer_risky_segment


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibrate(probability: float, params: dict) -> float:
    z = params["slope"] * float(_logit(probability)) + params["intercept"]
    return 1 / (1 + math.exp(-z))


def fit_calibration(model, X_train, y_train) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(clone(model), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    platt = LogisticRegression(C=1e6).fit(_logit(oof).reshape(-1, 1), y_train)
    return {"slope": float(platt.coef_[0, 0]), "intercept": float(platt.intercept_[0])}


if __name__ == "__main__":
    model = joblib.load("models/churn_model.pkl")
    df = clean_dataset(pd.read_csv("data/test_datafile.csv"))
    df = engineer_risky_segment(engineer_ratio_features(df))
    X, y = df.drop(columns=["churned", "customer_id"]), df["churned"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    params = fit_calibration(model, X_train, y_train)
    with open(os.path.join("models", "calibration.json"), "w") as f:
        json.dump(params, f, indent=2)

    raw = model.predict_proba(X_test)[:, 1]
    fixed = np.array([calibrate(p, params) for p in raw])
    print("test churn rate      ", round(y_test.mean(), 3))
    print("mean raw score       ", round(float(raw.mean()), 3), " Brier", round(float(((raw - y_test) ** 2).mean()), 4))
    print("mean calibrated score", round(float(fixed.mean()), 3), " Brier", round(float(((fixed - y_test) ** 2).mean()), 4))
