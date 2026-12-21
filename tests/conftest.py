import pytest


@pytest.fixture(autouse=True)
def temp_database(tmp_path, monkeypatch):
    """Tests never write to the real database."""
    monkeypatch.setenv("CHURN_DB", str(tmp_path / "test.db"))
