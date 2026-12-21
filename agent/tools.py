"""
tools.py

The five tools available to the retention agent, wrapped as LangChain
@tool-decorated functions. Each tool is self-contained: given the
arguments described in its schema, it does its job and returns a
structured result. The agent (agent.py) only ever sees these five
functions and their docstrings/schemas -- it never touches the model,
the dataset, or the offer catalog directly.

Adding another tool later means also defining it schemas.py to integrate it with the agent. The agent will then automatically see the new tool
"""

import os
import json
import uuid
from datetime import datetime, timezone

import joblib
import pandas as pd
from langchain_core.tools import tool

from src.data_cleaning import clean_dataset, engineer_ratio_features, engineer_risky_segment
from agent.offers import get_eligible_offers
from agent.schemas import (
    LookupCustomerOutput, CustomerProfile,
    PredictChurnOutput, RiskFactor,
    LogInteractionOutput,
    EscalateOutput,
)

# ---------------------------------------------------------------------------
# One-time module-level load: dataset, model, stats, explainer, metadata.
# Loaded once at import, reused across every tool call -- not reloaded
# per-request.
# ---------------------------------------------------------------------------

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_MODEL = joblib.load(os.path.join(_PROJECT_ROOT, "models", "churn_model.pkl"))
_IMPUTATION_STATS = joblib.load(os.path.join(_PROJECT_ROOT, "models", "imputation_stats.pkl"))
_EXPLAINER = joblib.load(os.path.join(_PROJECT_ROOT, "models", "shap_explainer.pkl"))

with open(os.path.join(_PROJECT_ROOT, "models", "feature_metadata.json")) as f:
    _FEATURE_META = json.load(f)

_NUMERIC_FEATURES = _FEATURE_META["numeric_features"]
_CATEGORICAL_FEATURES = _FEATURE_META["categorical_features"]
_FEATURE_COLS = _NUMERIC_FEATURES + _CATEGORICAL_FEATURES
_RISK_THRESHOLDS = _FEATURE_META["risk_tier_thresholds"]

_RAW_DF = pd.read_csv(os.path.join(_PROJECT_ROOT, "data", "test_datafile.csv"))
_CLEAN_DF = clean_dataset(_RAW_DF.copy(), stats=_IMPUTATION_STATS)
_CLEAN_DF = engineer_ratio_features(_CLEAN_DF)
_CLEAN_DF = engineer_risky_segment(_CLEAN_DF)
_CLEAN_DF = _CLEAN_DF.set_index("customer_id", drop=False)

# Interactions and escalations are appended to JSON Lines files in logs/.
# A real system would write to the CRM database instead.
_LOG_DIR = os.getenv("CHURN_LOG_DIR") or os.path.join(_PROJECT_ROOT, "logs")


def _append_log(filename: str, entry: dict) -> None:
    os.makedirs(_LOG_DIR, exist_ok=True)
    with open(os.path.join(_LOG_DIR, filename), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _assign_risk_tier(proba: float) -> str:
    if proba >= _RISK_THRESHOLDS["high"]:
        return "high"
    elif proba >= _RISK_THRESHOLDS["medium"]:
        return "medium"
    return "low"


def _get_customer_row(customer_id: str) -> pd.Series | None:
    if customer_id not in _CLEAN_DF.index:
        return None
    row = _CLEAN_DF.loc[customer_id]
    # .loc on a non-unique-safe index could return a DataFrame if duplicated;
    # we already enforced uniqueness in cleaning, but guard anyway
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    return row


def _source_feature(encoded_name: str) -> str:
    """Maps a model column (e.g. 'cat__contract_type_Two year') to its feature."""
    name = encoded_name.split("__", 1)[1]
    if encoded_name.startswith("cat__"):
        return next(f for f in _CATEGORICAL_FEATURES if name.startswith(f + "_"))
    return name


def _top_risk_factors(row: pd.Series, input_df: pd.DataFrame, limit: int = 3) -> list[dict]:
    """
    The features pushing this customer's risk UP, largest first. One-hot
    columns are summed back into their original feature, and features that
    lower the risk are left out.
    """
    prep = _MODEL.named_steps["prep"]
    shap_vals = _EXPLAINER.shap_values(prep.transform(input_df))[0]
    encoded = pd.Series(shap_vals, index=prep.get_feature_names_out())
    contrib = encoded.groupby(_source_feature).sum()
    top = contrib[contrib > 0].sort_values(ascending=False).head(limit)

    factors = []
    for feature, shap_value in top.items():
        value = row[feature]
        if feature == "risky_segment":
            value = "yes" if value else "no"
        elif isinstance(value, float):
            value = f"{value:.2f}".rstrip("0").rstrip(".")
        factors.append({"feature": feature, "value": str(value),
                        "shap_value": round(float(shap_value), 4)})
    return factors


#Tool 1: predict_churn

@tool
def predict_churn(customer_id: str) -> dict:
    """
    Predicts churn risk for a customer using the trained XGBoost model.

    Use this AFTER you know the customer exists (e.g. after calling
    lookup_customer), or directly if you only need the risk prediction.

    Args:
        customer_id: The customer's unique ID, e.g. 'TC-001234'.

    Returns a dict with:
        - churn_probability: float between 0 and 1
        - risk_tier: 'high', 'medium', or 'low'
        - top_risk_factors: up to 3 features raising this customer's
          risk, with the customer's value for each, derived from SHAP
        - error: present and non-null if the customer_id was not found
    """
    row = _get_customer_row(customer_id)
    if row is None:
        return {"error": f"No customer found with ID '{customer_id}'. "
                          f"Confirm the ID is correct before retrying."}

    input_df = pd.DataFrame([row[_FEATURE_COLS]])
    proba = float(_MODEL.predict_proba(input_df)[0, 1])
    risk_tier = _assign_risk_tier(proba)

    top_risk_factors = _top_risk_factors(row, input_df)

    result = PredictChurnOutput(
        churn_probability=round(proba, 4),
        risk_tier=risk_tier,
        top_risk_factors=[RiskFactor(**f) for f in top_risk_factors],
    )
    return result.model_dump()


# Tool 2: lookup_customer

@tool
def lookup_customer(customer_id: str) -> dict:
    """
    Looks up a customer's profile in the CRM (backed by the cleaned
    customer dataset). Use this first when a representative gives you
    a customer ID, before predicting churn risk or recommending offers.

    Args:
        customer_id: The customer's unique ID, e.g. 'TC-001234'.

    Returns a dict with:
        - found: bool
        - customer: profile fields (age, contract type, tenure, charges,
          satisfaction score, support ticket history, etc.) if found
        - error: a human-readable explanation if not found
    """
    row = _get_customer_row(customer_id)
    if row is None:
        result = LookupCustomerOutput(
            found=False,
            error=f"No customer found with ID '{customer_id}'. "
                  f"IDs follow the format 'TC-XXXXXX' -- please confirm "
                  f"the ID with the representative before retrying."
        )
        return result.model_dump()

    profile = CustomerProfile(
        customer_id=row["customer_id"],
        age=row["age"],
        gender=row["gender"],
        tenure_months=row["tenure_months"],
        contract_type=row["contract_type"],
        monthly_charges=row["monthly_charges"],
        total_charges=row["total_charges"],
        internet_service=row["internet_service"],
        phone_service=row["phone_service"],
        payment_method=row["payment_method"],
        satisfaction_score=row["satisfaction_score"],
        num_support_tickets=row["num_support_tickets"],
        num_additional_services=int(row["num_additional_services"]),
    )
    result = LookupCustomerOutput(found=True, customer=profile)
    return result.model_dump()


# Tool 3: get_retention_offers

@tool
def get_retention_offers(
    risk_tier: str,
    contract_type: str,
    tenure_months: float,
    monthly_charges: float | None = None,
) -> dict:
    """
    Returns every retention offer this customer is eligible for, given
    their risk tier, contract type, and tenure. Offer costs are computed
    specifically for this customer's monthly_charges, not flat averages.

    Use this AFTER calling predict_churn and lookup_customer, since it
    needs the customer's risk tier, contract type, and tenure as inputs.
    This tool does NOT pick a single "best" offer -- it returns all
    eligible options. Use your judgment, informed by the conversation,
    to recommend which one(s) to the representative.

    Args:
        risk_tier: 'high', 'medium', or 'low' (from predict_churn)
        contract_type: e.g. 'Month-to-month', 'One year', 'Two year'
        tenure_months: customer's tenure in months
        monthly_charges: customer's current monthly charges, used to
            compute offer-specific cost (optional -- a conservative
            dataset-average fallback is used if omitted)

    Returns a dict with:
        - offers: list of eligible offers, each with id, name,
          description, and estimated cost to the company
    """
    offers = get_eligible_offers(
        risk_tier=risk_tier,
        contract_type=contract_type,
        tenure_months=tenure_months,
        monthly_charges=monthly_charges,
    )
    return {"offers": offers}


# Tool 4: log_interaction

@tool
def log_interaction(
    customer_id: str,
    risk_tier: str,
    recommendation: str,
    churn_probability: float | None = None,
    offer_selected: str | None = None,
    representative_notes: str | None = None,
    status: str = "pending_followup",
) -> dict:
    """
    Logs this interaction to the CRM interaction history. Call this at
    the END of a conversation once you have a recommendation, so there
    is a record of the risk assessment and what was recommended.

    Args:
        customer_id: the customer this interaction is about
        risk_tier: 'high', 'medium', or 'low'
        recommendation: a concise, human-readable summary of what was
            recommended to the representative (not raw JSON)
        churn_probability: optional, the model's predicted probability
        offer_selected: optional, the offer_id chosen, if any
        representative_notes: optional, free-text notes
        status: one of 'resolved', 'escalated', 'pending_followup',
            'declined_offer'

    Returns a dict with log_id, timestamp, and success confirmation.
    """
    log_id = f"LOG-{uuid.uuid4().hex[:8]}"
    timestamp = datetime.now(timezone.utc)

    entry = {
        "log_id": log_id,
        "timestamp": timestamp.isoformat(),
        "customer_id": customer_id,
        "risk_tier": risk_tier,
        "churn_probability": churn_probability,
        "recommendation": recommendation,
        "offer_selected": offer_selected,
        "representative_notes": representative_notes,
        "status": status,
    }
    _append_log("interactions.jsonl", entry)

    result = LogInteractionOutput(log_id=log_id, timestamp=timestamp, success=True)
    return result.model_dump()


# ---------------------------------------------------------------------------
# Tool 5: escalate_to_supervisor
# ---------------------------------------------------------------------------

@tool
def escalate_to_supervisor(
    reason: str,
    context_summary: str,
    customer_id: str | None = None,
) -> dict:
    """
    Escalates the current case to a human supervisor. Use this when:
    - The customer or representative mentions legal action, a lawyer,
      or regulatory complaints (reason='legal_threat')
    - There's a billing dispute you cannot resolve with available tools
      (reason='billing_dispute')
    - The situation is too complex or sensitive for an automated
      recommendation (reason='complex_complaint')
    - The request is outside what your tools can address
      (reason='outside_agent_scope')
    - The representative explicitly asks to speak to a supervisor
      (reason='representative_requested')

    Do NOT attempt to resolve legal threats or complex disputes yourself --
    escalate them.

    Args:
        reason: one of 'legal_threat', 'billing_dispute',
            'complex_complaint', 'outside_agent_scope',
            'representative_requested'
        context_summary: a concise summary of the situation so far, for
            the supervisor picking this up
        customer_id: optional, may be unknown if escalating before
            identifying the customer

    Returns a dict with escalation_id, timestamp, and routed_to.
    """
    escalation_id = f"ESC-{uuid.uuid4().hex[:8]}"
    timestamp = datetime.now(timezone.utc)

    routed_to = {
        "legal_threat": "Legal & Compliance Team",
        "billing_dispute": "Billing Resolution Team",
        "complex_complaint": "Senior Retention Supervisor",
        "outside_agent_scope": "General Support Supervisor",
        "representative_requested": "On-Duty Supervisor",
    }.get(reason, "On-Duty Supervisor")

    entry = {
        "escalation_id": escalation_id,
        "timestamp": timestamp.isoformat(),
        "customer_id": customer_id,
        "reason": reason,
        "context_summary": context_summary,
        "routed_to": routed_to,
    }
    _append_log("escalations.jsonl", entry)

    result = EscalateOutput(escalation_id=escalation_id, timestamp=timestamp, routed_to=routed_to)
    return result.model_dump()


# ---------------------------------------------------------------------------
# Exported tool list -- agent.py imports ONLY this.
# ---------------------------------------------------------------------------

TOOLS = [
    predict_churn,
    lookup_customer,
    get_retention_offers,
    log_interaction,
    escalate_to_supervisor,
]