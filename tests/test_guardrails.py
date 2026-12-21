"""
Runs the real agent graph with a scripted stand-in for the LLM, so the rules
are tested against a model that misbehaves. No API key needed.
"""
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from agent import db
from agent.agent import Conversation
from agent.guardrails import mentions_legal_threat


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call-{name}"}])


def say(text):
    return AIMessage(content=text)


def conversation(*replies):
    return Conversation(llm=ScriptedModel(messages=iter(replies)))


def log_call():
    return call("log_interaction", customer_id="TC-000124", status="resolved", offer_id="OFF-003")


def test_nothing_is_logged_before_approval():
    chat = conversation(log_call(), say("Saved."))
    result = chat.send("They accepted the service credit")
    assert result["pending"]["calls"][0]["offer_id"] == "OFF-003"
    assert db.fetch("interactions") == []

    result = chat.decide(approve=True)
    assert result["pending"] is None and result["output"] == "Saved."
    assert len(db.fetch("interactions")) == 1


def test_cancelled_log_is_not_saved():
    chat = conversation(log_call(), say("Not saved."))
    chat.send("They accepted the service credit")
    assert chat.decide(approve=False)["output"] == "Not saved."
    assert db.fetch("interactions") == []


def test_no_new_message_while_approval_is_pending():
    chat = conversation(log_call())
    chat.send("They accepted")
    assert chat.send("something else")["error"] == "approval pending"


def test_offers_are_blocked_after_a_legal_threat():
    chat = conversation(call("get_retention_offers", customer_id="TC-000124"), say("ok"),
                        call("get_retention_offers", customer_id="TC-000124"), say("ok"))
    first = chat.send("TC-000124 says they will sue us")
    later = chat.send("What can I offer them?")
    for result in (first, later):
        offers = [s for s in result["intermediate_steps"] if s["tool"] == "get_retention_offers"]
        assert offers[0]["output"].startswith("Blocked")


def test_legal_threat_is_escalated_even_if_the_model_ignores_it():
    result = conversation(say("Offer them a discount.")).send("They are calling their lawyer")
    assert result["output"].startswith("Escalated to the Legal & Compliance Team")
    assert len(db.fetch("escalations")) == 1


def test_model_failure_is_reported_and_the_call_can_continue():
    chat = conversation()  # no replies: the first turn fails
    assert chat.send("hello")["error"] is not None


def test_missing_key_is_reported_not_raised(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert "GOOGLE_API_KEY" in Conversation().send("hello")["error"]


@pytest.mark.parametrize("text,expected", [
    ("I'll sue you", True), ("talking to my attorney", True), ("report you to the regulator", True),
    ("there is an issue with the bill", False), ("they want to pursue a cheaper plan", False),
])
def test_legal_threat_detection(text, expected):
    assert mentions_legal_threat(text) is expected


def test_stray_fragment_reply_is_retried():
    result = conversation(say("num_support_tickets:1"), say("Offer the service credit.")).send("hello")
    assert result["output"] == "Offer the service credit."
