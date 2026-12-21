from fastapi.testclient import TestClient

from agent import service
from api import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok", "customers": 5000}


def test_customer_risk_and_offers():
    assert client.get("/customers/TC-000124").json()["customer_id"] == "TC-000124"
    assert client.get("/customers/TC-000124/risk").json()["risk_tier"] == "medium"
    assert client.get("/customers/TC-000124/offers").json()


def test_unknown_customer_is_404():
    for suffix in ("", "/risk", "/offers"):
        assert client.get(f"/customers/TC-999999{suffix}").status_code == 404


def test_records():
    service.escalate("legal_threat", "test")
    assert client.get("/escalations").json()[0]["reason"] == "legal_threat"
    assert client.get("/interactions").json() == []
    assert client.get("/nothing").status_code == 404
