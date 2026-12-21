from datetime import datetime
from typing import Literal, Optional
from pydantic import BaseModel, Field

#tool 1: predict churn
class PredictChurnInput(BaseModel):
    customer_id: str = Field(description="The unique customer ID, e.g. 'TC-001234'")


class RiskFactor(BaseModel):
    feature: str
    value: str  # the customer's actual value for this feature
    shap_value: float  # always positive: only factors that raise risk are reported


class PredictChurnOutput(BaseModel):
    churn_probability: float
    risk_tier: Literal["high", "medium", "low"]
    top_risk_factors: list[RiskFactor]

#tool 2: lookup customer

class LookupCustomerInput(BaseModel):
    customer_id: str = Field(description="The unique customer ID, e.g. 'TC-001234'")


class CustomerProfile(BaseModel):
    customer_id: str
    age: float
    gender: str
    tenure_months: float
    contract_type: str
    monthly_charges: float
    total_charges: float
    internet_service: str
    phone_service: str
    payment_method: str
    satisfaction_score: float
    num_support_tickets: float
    num_additional_services: int


class LookupCustomerOutput(BaseModel):
    found: bool
    customer: Optional[CustomerProfile] = None
    error: Optional[str] = None

#tool 3: get retention offers
class GetRetentionOffersInput(BaseModel):
    risk_tier: Literal["high", "medium", "low"]
    contract_type: str
    customer_value: Optional[Literal["high", "standard"]] = Field(
        default=None,
        description="Optional customer value segment, used to bias toward "
                    "higher- or lower-cost offers. If omitted, value-tier "
                    "filtering is skipped."
    )


class RetentionOffer(BaseModel):
    offer_id: str
    name: str
    description: str
    estimated_cost_to_company: float
    eligible_risk_tiers: list[str]
    eligible_contract_types: list[str]


class GetRetentionOffersOutput(BaseModel):
    offers: list[RetentionOffer]


#tool 4: log interaction

class LogInteractionInput(BaseModel):
    customer_id: str
    risk_tier: Literal["high", "medium", "low"]
    churn_probability: Optional[float] = None
    recommendation: str = Field(description="The recommendation given to the representative")
    offer_selected: Optional[str] = Field(default=None, description="offer_id, if one was chosen")
    representative_notes: Optional[str] = None
    status: Literal["resolved", "escalated", "pending_followup", "declined_offer"] = "pending_followup"


class LogInteractionOutput(BaseModel):
    log_id: str
    timestamp: datetime
    success: bool

#tool 5: escalate to supervisor

class EscalateInput(BaseModel):
    customer_id: Optional[str] = Field(
        default=None,
        description="May be None if escalation happens before a customer is identified."
    )
    reason: Literal[
        "legal_threat", "billing_dispute", "complex_complaint",
        "outside_agent_scope", "representative_requested"
    ]
    context_summary: str = Field(
        description="A concise summary of the conversation so far, for the supervisor."
    )


class EscalateOutput(BaseModel):
    escalation_id: str
    timestamp: datetime
    routed_to: str