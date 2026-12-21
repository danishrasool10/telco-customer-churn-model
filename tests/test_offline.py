"""Tests that need no API key or network. Run from project root: python -m pytest"""
import pandas as pd
import pytest

from agent import tools
from agent.offers import get_eligible_offers
from src.data_cleaning import clean_dataset


def test_blanks_are_filled_not_turned_into_text():
    raw = pd.read_csv("data/test_datafile.csv")
    clean = clean_dataset(raw.copy(), stats=tools._IMPUTATION_STATS)
    encoder = tools._MODEL.named_steps["prep"].named_transformers_["cat"].named_steps["encoder"]
    for column, known in zip(tools._CATEGORICAL_FEATURES, encoder.categories_):
        assert clean[column].notna().all(), column
        assert set(clean[column]) <= set(known), column


def test_risk_factors_only_raise_risk():
    for customer_id in tools._CLEAN_DF.index[:100]:
        result = tools.predict_churn.invoke({"customer_id": customer_id})
        factors = result["top_risk_factors"]
        assert len(factors) <= 3
        assert all(f["shap_value"] > 0 for f in factors)
        assert all(f["feature"] in tools._FEATURE_COLS for f in factors)


def test_unknown_customer():
    assert "error" in tools.predict_churn.invoke({"customer_id": "TC-999999"})
    assert tools.lookup_customer.invoke({"customer_id": "TC-999999"})["found"] is False


@pytest.mark.parametrize("tier", ["low", "medium", "high"])
def test_offers_respect_eligibility(tier):
    offers = get_eligible_offers(tier, "Two year", tenure_months=1, monthly_charges=100)
    assert all(tier in o["eligible_risk_tiers"] for o in offers)
    assert "OFF-002" not in [o["offer_id"] for o in offers]  # month-to-month only


def test_logs_are_written(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_LOG_DIR", str(tmp_path))
    tools.log_interaction.invoke({"customer_id": "TC-000124", "risk_tier": "medium",
                                  "recommendation": "test"})
    tools.escalate_to_supervisor.invoke({"reason": "legal_threat", "context_summary": "test"})
    assert (tmp_path / "interactions.jsonl").read_text().count("\n") == 1
    assert (tmp_path / "escalations.jsonl").read_text().count("\n") == 1


def test_missing_key_is_reported_not_raised(monkeypatch):
    from agent import agent
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(agent, "_agent", None)
    result = agent.run_agent("hello", history=[])
    assert "GOOGLE_API_KEY" in result["error"]
