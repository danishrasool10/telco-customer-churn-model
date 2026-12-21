"""Model, data and offer tests. No API key or network needed."""
import pandas as pd
import pytest

from agent import db, service, tools
from agent.offers import OFFER_CATALOG, get_eligible_offers
from src.data_cleaning import clean_dataset


def test_blanks_are_filled_not_turned_into_text():
    raw = pd.read_csv("data/test_datafile.csv")
    clean = clean_dataset(raw.copy(), stats=service.IMPUTATION_STATS)
    encoder = service.MODEL.named_steps["prep"].named_transformers_["cat"].named_steps["encoder"]
    for column, known in zip(service.CATEGORICAL_FEATURES, encoder.categories_):
        assert clean[column].notna().all(), column
        assert set(clean[column]) <= set(known), column


def test_risk_factors_only_raise_risk():
    for customer_id in service.CUSTOMERS.index[:100]:
        factors = service.assess_risk(customer_id)["top_risk_factors"]
        assert len(factors) <= 3
        assert all(f["shap_value"] > 0 and f["feature"] in service.FEATURE_COLS for f in factors)


def test_calibrated_probability_matches_the_churn_rate():
    sample = service.CUSTOMERS.sample(400, random_state=0)
    mean = sum(service.assess_risk(c)["churn_probability"] for c in sample.index) / len(sample)
    assert abs(mean - sample["churned"].mean()) < 0.05


def test_model_never_sees_the_score():
    result = tools.predict_churn.invoke({"customer_id": "TC-000124"})
    assert set(result) == {"risk_tier", "top_risk_factors"}


def test_unknown_customer():
    assert "error" in tools.predict_churn.invoke({"customer_id": "TC-999999"})
    assert "error" in tools.get_retention_offers.invoke({"customer_id": "TC-999999"})
    assert tools.lookup_customer.invoke({"customer_id": "TC-999999"})["found"] is False


@pytest.mark.parametrize("tier", ["low", "medium", "high"])
def test_offers_respect_eligibility_and_are_ranked(tier):
    offers = get_eligible_offers(tier, "Two year", tenure_months=1, monthly_charges=100,
                                 churn_probability=0.5)
    by_id = {o.offer_id: o for o in OFFER_CATALOG}
    assert all(tier in by_id[o["offer_id"]].eligible_risk_tiers for o in offers)
    assert "OFF-002" not in [o["offer_id"] for o in offers]  # month-to-month only
    values = [o["expected_net_value"] for o in offers]
    assert values == sorted(values, reverse=True)


def test_ineligible_offer_cannot_be_logged():
    result = tools.log_interaction.invoke(
        {"customer_id": "TC-000124", "status": "resolved", "offer_id": "OFF-005"})
    assert result["success"] is False
    assert db.fetch("interactions") == []


def test_outcomes_and_escalations_are_stored():
    tools.log_interaction.invoke({"customer_id": "TC-000124", "status": "resolved", "offer_id": "OFF-003"})
    tools.escalate_to_supervisor.invoke({"reason": "legal_threat", "context_summary": "test"})
    assert db.fetch("interactions")[0]["offer_id"] == "OFF-003"
    assert db.fetch("escalations")[0]["routed_to"] == "Legal & Compliance Team"
