"""Drives the Streamlit page without a browser. The model is a scripted stand-in."""
import pytest
from streamlit.testing.v1 import AppTest

from agent import agent, db
from tests.test_guardrails import ScriptedModel, log_call, say


@pytest.fixture
def page(monkeypatch):
    def start(key="test", replies=()):
        monkeypatch.setenv("GOOGLE_API_KEY", key)
        monkeypatch.setenv("GEMINI_API_KEY", "")
        monkeypatch.setattr(agent, "_build_llm", lambda: ScriptedModel(messages=iter(replies)))
        at = AppTest.from_file("../app.py", default_timeout=60).run()
        assert not at.exception
        return at
    return start


def test_customer_panel_works_without_a_key(page):
    at = page(key="")
    assert at.chat_input[0].disabled
    at.text_input[0].set_value("tc-000124").run()
    assert not at.exception
    assert at.metric[0].value == "MEDIUM"
    assert any("Annual Plan Switch Bonus" in m.value for m in at.markdown)


def test_unknown_customer_shows_an_error(page):
    at = page()
    at.text_input[0].set_value("TC-999999").run()
    assert "No customer found" in at.error[0].value


@pytest.mark.parametrize("button,saved", [("Save", 1), ("Cancel", 0)])
def test_outcome_is_saved_only_when_approved(page, button, saved):
    at = page(replies=[log_call(), say("Done.")])
    at.chat_input[0].set_value("They accepted the service credit").run()
    assert db.fetch("interactions") == []
    assert at.chat_input[0].disabled
    next(b for b in at.button if b.label == button).click().run()
    assert not at.exception
    assert len(db.fetch("interactions")) == saved
    assert not at.chat_input[0].disabled


def test_message_limit(page, monkeypatch):
    monkeypatch.setenv("MAX_MESSAGES", "1")
    at = page(replies=[say("Hi.")])
    at.chat_input[0].set_value("hello").run()
    assert at.chat_input[0].disabled


def test_offers_that_lose_money_are_marked(page):
    at = page()
    at.text_input[0].set_value("TC-004821").run()
    assert any("-\\$8" in m.value for m in at.markdown)
    assert any("No offer is expected to pay for itself" in c.value for c in at.caption)
