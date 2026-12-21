"""
The five tools the agent can call. They are thin wrappers over agent.service.

The model supplies as little as possible: a customer ID, and for outcomes a
status and offer ID. Risk tier, eligibility and costs are worked out in code,
and the model never sees the churn score.
"""
from typing import Literal

from langchain_core.tools import tool

from agent import service


@tool
def lookup_customer(customer_id: str) -> dict:
    """
    Looks up a customer's profile. Use this first when given a customer ID.

    Args:
        customer_id: e.g. 'TC-000124'
    """
    try:
        return {"found": True, "customer": service.get_profile(customer_id)}
    except service.UnknownCustomer as e:
        return {"found": False, "error": str(e)}


@tool
def predict_churn(customer_id: str) -> dict:
    """
    Returns the customer's churn risk tier (high, medium or low) and up to 3
    features raising that risk, each with the customer's value.

    Args:
        customer_id: e.g. 'TC-000124'
    """
    try:
        risk = service.assess_risk(customer_id)
    except service.UnknownCustomer as e:
        return {"error": str(e)}
    return {
        "risk_tier": risk["risk_tier"],
        "top_risk_factors": [{"factor": service.FEATURE_LABELS[f["feature"]], "value": f["value"]}
                             for f in risk["top_risk_factors"]],
    }


@tool
def get_retention_offers(customer_id: str) -> dict:
    """
    Returns every retention offer this customer is eligible for, best expected
    value first, with the cost to the company. A negative expected_net_value
    means the offer is expected to cost more than it saves.

    Args:
        customer_id: e.g. 'TC-000124'
    """
    try:
        return {"offers": service.offers_for(customer_id)}
    except service.UnknownCustomer as e:
        return {"error": str(e)}


@tool
def log_interaction(
    customer_id: str,
    status: Literal["resolved", "declined_offer", "pending_followup", "escalated"],
    offer_id: str | None = None,
    notes: str | None = None,
) -> dict:
    """
    Records the outcome of a call. Call this only after the representative has
    said what happened. The representative is asked to confirm before it is saved.

    Args:
        customer_id: e.g. 'TC-000124'
        status: 'resolved' (offer accepted), 'declined_offer',
            'pending_followup' or 'escalated'
        offer_id: the offer concerned, e.g. 'OFF-003', if any
        notes: short free text
    """
    try:
        entry = service.record_interaction(customer_id, status, offer_id, notes)
    except ValueError as e:  # includes UnknownCustomer
        return {"success": False, "error": str(e)}
    return {"success": True, "log_id": entry["log_id"]}


@tool
def escalate_to_supervisor(
    reason: Literal["legal_threat", "billing_dispute", "complex_complaint",
                    "outside_agent_scope", "representative_requested"],
    context_summary: str,
    customer_id: str | None = None,
) -> dict:
    """
    Hands the case to a human. Use immediately for legal or regulatory threats,
    billing disputes, sensitive complaints, requests outside your tools, or when
    the representative asks for a supervisor.

    Args:
        reason: why it is being escalated
        context_summary: short summary for the person picking it up
        customer_id: if known
    """
    entry = service.escalate(reason, context_summary, customer_id)
    return {"escalation_id": entry["escalation_id"], "routed_to": entry["routed_to"]}


TOOLS = [lookup_customer, predict_churn, get_retention_offers, log_interaction, escalate_to_supervisor]
