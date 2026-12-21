"""
offers.py

Retention offer catalog and filtering logic.

Design notes:
- offer costs are dynamically calculated after every customers monthly and total charges
- Eligibility filtering (risk tier, contract type, minimum tenure) is deterministic and rule-based.
which offer to give is dynamically calculated by the agent every time 
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class OfferDefinition:
    offer_id: str
    name: str
    description_template: str  # may contain {discount_pct}, {credit_amount}, etc.
    discount_pct: Optional[float]   # e.g. 0.15 for 15% off monthly charges
    discount_months: Optional[int]  # how many months the discount applies for
    flat_credit: Optional[float]    # one-time statement credit, if any
    min_tenure_months: float
    eligible_risk_tiers: list[str]
    eligible_contract_types: list[str]  # "any" matches every contract type


OFFER_CATALOG: list[OfferDefinition] = [
    OfferDefinition(
        offer_id="OFF-001",
        name="Loyalty Discount",
        description_template="{discount_pct:.0f}% off monthly bill for {discount_months} months",
        discount_pct=0.15,
        discount_months=6,
        flat_credit=None,
        min_tenure_months=12,
        eligible_risk_tiers=["medium", "high"],
        eligible_contract_types=["any"],
    ),
    OfferDefinition(
        offer_id="OFF-002",
        name="Contract Lock-In Incentive",
        description_template="{discount_pct:.0f}% off for {discount_months} months in exchange for upgrading to a 1- or 2-year contract",
        discount_pct=0.25,
        discount_months=12,
        flat_credit=None,
        min_tenure_months=0,
        eligible_risk_tiers=["high"],
        eligible_contract_types=["Month-to-month"],
    ),
    OfferDefinition(
        offer_id="OFF-003",
        name="Service Credit",
        description_template="One-time ${credit_amount:.0f} account credit, no commitment required",
        discount_pct=None,
        discount_months=None,
        flat_credit=30.0,
        min_tenure_months=0,
        eligible_risk_tiers=["low", "medium"],
        eligible_contract_types=["any"],
    ),
    OfferDefinition(
        offer_id="OFF-004",
        name="Free Service Upgrade",
        description_template="One free service tier upgrade for 3 months, no charge",
        discount_pct=None,
        discount_months=3,
        flat_credit=None,
        min_tenure_months=6,
        eligible_risk_tiers=["medium", "high"],
        eligible_contract_types=["any"],
    ),
    OfferDefinition(
        offer_id="OFF-005",
        name="Premium Loyalty Reward",
        description_template="{discount_pct:.0f}% off for {discount_months} months plus free premium support line",
        discount_pct=0.20,
        discount_months=12,
        flat_credit=None,
        min_tenure_months=24,
        eligible_risk_tiers=["high"],
        eligible_contract_types=["any"],
    ),
    OfferDefinition(
        offer_id="OFF-006",
        name="Win-Back Bundle",
        description_template="{discount_pct:.0f}% off for {discount_months} months plus waived support fees -- our most aggressive retention offer",
        discount_pct=0.30,
        discount_months=6,
        flat_credit=None,
        min_tenure_months=0,
        eligible_risk_tiers=["high"],
        eligible_contract_types=["Month-to-month"],
    ),
    OfferDefinition(
        offer_id="OFF-007",
        name="Satisfaction Check-In",
        description_template="No discount -- a proactive support call from a senior rep to address concerns directly",
        discount_pct=None,
        discount_months=None,
        flat_credit=None,
        min_tenure_months=0,
        eligible_risk_tiers=["low", "medium"],
        eligible_contract_types=["any"],
    ),
    OfferDefinition(
        offer_id="OFF-008",
        name="Annual Plan Switch Bonus",
        description_template="${credit_amount:.0f} statement credit for switching from month-to-month to an annual contract",
        discount_pct=None,
        discount_months=None,
        flat_credit=50.0,
        min_tenure_months=3,
        eligible_risk_tiers=["medium", "high"],
        eligible_contract_types=["Month-to-month"],
    ),
]


def _is_eligible(offer: OfferDefinition, risk_tier: str, contract_type: str, tenure_months: float) -> bool:
    if risk_tier not in offer.eligible_risk_tiers:
        return False
    if "any" not in offer.eligible_contract_types and contract_type not in offer.eligible_contract_types:
        return False
    if tenure_months < offer.min_tenure_months:
        return False
    return True


def _compute_cost(offer: OfferDefinition, monthly_charges: Optional[float]) -> float:
    """
    computes the estimated cost to the company for this offer, based on the customer's monthly charges.
    If monthly_charges is None, a fallback average of $65/month is used.
    if no monthly_charges are provided then the model silently returns $0.
    """
    fallback_monthly = 65.0
    charges = monthly_charges if monthly_charges is not None else fallback_monthly

    cost = 0.0
    if offer.discount_pct is not None and offer.discount_months is not None:
        cost += charges * offer.discount_pct * offer.discount_months
    if offer.flat_credit is not None:
        cost += offer.flat_credit
    return round(cost, 2)


def _render_description(offer: OfferDefinition, cost: float) -> str:
    return offer.description_template.format(
        discount_pct=(offer.discount_pct * 100) if offer.discount_pct else 0,
        discount_months=offer.discount_months or 0,
        credit_amount=offer.flat_credit or 0,
    )


def get_eligible_offers(
    risk_tier: str,
    contract_type: str,
    tenure_months: float,
    monthly_charges: Optional[float] = None,
) -> list[dict]:
    """
    Returns every offer this customer qualifies for, each with a cost
    computed specifically for their monthly_charges (not a flat average).
    Does not rank or pick a single "best" offer -- that judgment is left
    to the agent's reasoning over the full conversation.
    """
    results = []
    for offer in OFFER_CATALOG:
        if not _is_eligible(offer, risk_tier, contract_type, tenure_months):
            continue
        cost = _compute_cost(offer, monthly_charges)
        results.append({
            "offer_id": offer.offer_id,
            "name": offer.name,
            "description": _render_description(offer, cost),
            "estimated_cost_to_company": cost,
            "eligible_risk_tiers": offer.eligible_risk_tiers,
            "eligible_contract_types": offer.eligible_contract_types,
        })
    return results