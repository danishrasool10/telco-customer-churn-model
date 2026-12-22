"""
Business logic shared by the agent tools, the Streamlit app and the API:
customer lookup, risk assessment, offers, logging and escalation.
"""
import json
import os
import uuid
from datetime import datetime, timezone

import joblib
import pandas as pd

from agent import db
from agent.offers import get_eligible_offers
from src.calibration import calibrate
from src.data_cleaning import clean_dataset, engineer_ratio_features, engineer_risky_segment

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _path(*parts: str) -> str:
    return os.path.join(_ROOT, *parts)


def _json(name: str) -> dict:
    with open(_path("models", name)) as f:
        return json.load(f)


# Loaded once and reused for every request
MODEL = joblib.load(_path("models", "churn_model.pkl"))
IMPUTATION_STATS = joblib.load(_path("models", "imputation_stats.pkl"))
EXPLAINER = joblib.load(_path("models", "shap_explainer.pkl"))
CALIBRATION = _json("calibration.json")
_META = _json("feature_metadata.json")

CATEGORICAL_FEATURES = _META["categorical_features"]
FEATURE_COLS = _META["numeric_features"] + CATEGORICAL_FEATURES
_THRESHOLDS = _META["risk_tier_thresholds"]

CUSTOMERS = engineer_risky_segment(engineer_ratio_features(
    clean_dataset(pd.read_csv(_path("data", "test_datafile.csv")), stats=IMPUTATION_STATS)
)).set_index("customer_id", drop=False)

# Plain-English names, so internal column names never reach the model or screen
FEATURE_LABELS = {
    "age": "age", "tenure_months": "months as a customer", "monthly_charges": "monthly bill",
    "total_charges": "total paid to date", "avg_monthly_gb_used": "data used per month (GB)",
    "num_support_tickets": "support tickets", "avg_monthly_minutes": "call minutes per month",
    "satisfaction_score": "satisfaction out of 10", "num_additional_services": "add-on services",
    "tickets_per_tenure": "support tickets per month with us",
    "risky_segment": "month-to-month and low satisfaction", "gender": "gender",
    "contract_type": "contract", "internet_service": "internet service",
    "phone_service": "phone service", "payment_method": "payment method",
}

PROFILE_FIELDS = [
    "customer_id", "age", "gender", "tenure_months", "contract_type", "monthly_charges",
    "total_charges", "internet_service", "phone_service", "payment_method",
    "satisfaction_score", "num_support_tickets", "num_additional_services",
]

ROUTES = {
    "legal_threat": "Legal & Compliance Team",
    "billing_dispute": "Billing Resolution Team",
    "complex_complaint": "Senior Retention Supervisor",
    "outside_agent_scope": "General Support Supervisor",
    "representative_requested": "On-Duty Supervisor",
}


class UnknownCustomer(ValueError):
    def __init__(self, customer_id: str):
        super().__init__(f"No customer found with ID '{customer_id}'. IDs look like 'TC-000124'.")


def normalise_id(customer_id: str) -> str:
    return customer_id.strip().upper()


def _row(customer_id: str) -> pd.Series:
    customer_id = normalise_id(customer_id)
    if customer_id not in CUSTOMERS.index:
        raise UnknownCustomer(customer_id)
    return CUSTOMERS.loc[customer_id]


def get_profile(customer_id: str) -> dict:
    row = _row(customer_id)
    return {f: (row[f].item() if hasattr(row[f], "item") else row[f]) for f in PROFILE_FIELDS}


def risk_tier(score: float) -> str:
    if score >= _THRESHOLDS["high"]:
        return "high"
    return "medium" if score >= _THRESHOLDS["medium"] else "low"


def _source_feature(encoded_name: str) -> str:
    """Maps a model column (e.g. 'cat__contract_type_Two year') to its feature."""
    name = encoded_name.split("__", 1)[1]
    if encoded_name.startswith("cat__"):
        return next(f for f in CATEGORICAL_FEATURES if name.startswith(f + "_"))
    return name


def _risk_factors(row: pd.Series, input_df: pd.DataFrame, limit: int = 3) -> list[dict]:
    """
    The features pushing this customer's risk UP, largest first. One-hot
    columns are summed back into their original feature, and features that
    lower the risk are left out.
    """
    prep = MODEL.named_steps["prep"]
    shap_values = EXPLAINER.shap_values(prep.transform(input_df))[0]
    contrib = pd.Series(shap_values, index=prep.get_feature_names_out()).groupby(_source_feature).sum()

    factors = []
    for feature, value_of_shap in contrib[contrib > 0].sort_values(ascending=False).head(limit).items():
        value = row[feature]
        if feature == "risky_segment":
            value = "yes" if value else "no"
        elif isinstance(value, float):
            value = f"{value:.2f}".rstrip("0").rstrip(".")
        factors.append({"feature": feature, "value": str(value), "shap_value": round(float(value_of_shap), 4)})
    return factors


def assess_risk(customer_id: str) -> dict:
    row = _row(customer_id)
    input_df = pd.DataFrame([row[FEATURE_COLS]])
    score = float(MODEL.predict_proba(input_df)[0, 1])
    return {
        "score": round(score, 4),  # raw model score, used for the tier
        "churn_probability": round(calibrate(score, CALIBRATION), 4),
        "risk_tier": risk_tier(score),
        "top_risk_factors": _risk_factors(row, input_df),
    }


def offers_for(customer_id: str) -> list[dict]:
    profile = get_profile(customer_id)
    risk = assess_risk(customer_id)
    return get_eligible_offers(
        risk_tier=risk["risk_tier"],
        contract_type=profile["contract_type"],
        tenure_months=profile["tenure_months"],
        monthly_charges=profile["monthly_charges"],
        churn_probability=risk["churn_probability"],
    )


def record_interaction(customer_id: str, status: str, offer_id: str | None = None,
                       notes: str | None = None) -> dict:
    """Stores an outcome. Rejects offers this customer does not qualify for."""
    customer_id = normalise_id(customer_id)
    risk = assess_risk(customer_id)
    offer_id = offer_id.strip().upper() if offer_id else None
    if offer_id:
        eligible = [o["offer_id"] for o in offers_for(customer_id)]
        if offer_id not in eligible:
            raise ValueError(f"{offer_id} is not available to this customer. Eligible: {eligible}")
    entry = {
        "log_id": f"LOG-{uuid.uuid4().hex[:8]}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "customer_id": customer_id,
        "risk_tier": risk["risk_tier"],
        "churn_probability": risk["churn_probability"],
        "status": status,
        "offer_id": offer_id,
        "notes": notes,
    }
    db.insert("interactions", entry)
    return entry


def escalate(reason: str, context_summary: str, customer_id: str | None = None) -> dict:
    entry = {
        "escalation_id": f"ESC-{uuid.uuid4().hex[:8]}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "customer_id": normalise_id(customer_id) if customer_id else None,
        "reason": reason,
        "context_summary": context_summary,
        "routed_to": ROUTES.get(reason, "On-Duty Supervisor"),
    }
    db.insert("escalations", entry)
    return entry
