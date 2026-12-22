"""
Rules that must hold whatever the model decides to do. The prompt asks for the
same behaviour; this code enforces it.
"""
import re

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

# Deliberately broad: escalating when unnecessary is cheaper than missing one.
_LEGAL = re.compile(
    r"\b(lawyers?|attorneys?|solicitors?|barristers?|sue|sues|sued|suing|lawsuits?|litigation|"
    r"legal (?:action|proceedings|threats?|team|case|claim)|(?:to|in|consumer|small claims) court|"
    r"regulators?|regulatory (?:body|authority|complaint)|ombuds(?:man|person))\b",
    re.IGNORECASE,
)


def mentions_legal_threat(text: str) -> bool:
    return bool(_LEGAL.search(text))


# A reply that is nothing but a field name, e.g. "num_support_tickets:1"
_FRAGMENT = re.compile(r"^\W*[a-z]+(?:_[a-z]+)+\s*(?:[:=].{0,20})?$")


def is_broken_reply(text: str) -> bool:
    return not text.strip() or bool(_FRAGMENT.match(text.strip()))


class RetryBrokenReply(AgentMiddleware):
    """Asks the model once more if its final reply is empty or a stray fragment."""

    def wrap_model_call(self, request, handler):
        response = handler(request)
        message = response.result[-1]
        if not message.tool_calls and is_broken_reply(str(message.text)):
            response = handler(request)
        return response


class NoOffersAfterLegalThreat(AgentMiddleware):
    """Blocks retention offers for the rest of a call once legal action is mentioned."""

    def wrap_tool_call(self, request, handler):
        if request.tool_call["name"] == "get_retention_offers" and any(
            m.type == "human" and mentions_legal_threat(str(m.text)) for m in request.state["messages"]
        ):
            return ToolMessage(
                content="Blocked: legal action was mentioned on this call, so no retention offers "
                        "may be made. Escalate with reason 'legal_threat'.",
                tool_call_id=request.tool_call["id"],
                status="error",
            )
        return handler(request)
