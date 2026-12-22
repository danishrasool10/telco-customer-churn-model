"""
Wires the LLM (Google Gemini), tools, prompt and guardrails into a LangGraph
agent. A Conversation is one customer call.

Nothing is logged without the representative's approval: when the model calls
log_interaction the graph pauses, and Conversation.decide() resumes it.
"""
import json
import os
import re
import traceback
import uuid

import truststore
from dotenv import load_dotenv

load_dotenv()

# SSL: certificates are always verified. truststore makes Python use the
# operating system's certificate store, which already trusts a corporate
# proxy's certificate on a managed machine. It must be injected before any
# HTTP client is imported. CORPORATE_CA_BUNDLE adds an extra CA file.
truststore.inject_into_ssl()
if os.getenv("CORPORATE_CA_BUNDLE"):
    os.environ["SSL_CERT_FILE"] = os.environ["CORPORATE_CA_BUNDLE"]

from langchain.agents import create_agent  # noqa: E402
from langchain.agents.middleware import HumanInTheLoopMiddleware  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402

from agent import service  # noqa: E402
from agent.guardrails import NoOffersAfterLegalThreat, RetryBrokenReply, mentions_legal_threat  # noqa: E402
from agent.prompts import SYSTEM_PROMPT  # noqa: E402
from agent.tools import TOOLS  # noqa: E402

DEFAULT_MODEL = "gemini-3.5-flash-lite"
_ERROR_REPLY = ("I could not complete this request. Please try again, or escalate "
                "manually if it keeps happening.")
_BUSY_REPLY = "The AI service is busy. Wait a minute and try again. The customer panel still works."
_DAILY_LIMIT_REPLY = ("The AI service's usage limit for today has been reached, so chat is off until it "
                      "resets. The customer panel still works.")
_CUSTOMER_ID = re.compile(r"\bTC-\d{6}\b", re.IGNORECASE)


def model_name() -> str:
    return os.getenv("GOOGLE_MODEL") or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL


def _build_llm() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY not found. "
            "Add it to your .env file at the project root: GOOGLE_API_KEY=your_key_here"
        )
    return ChatGoogleGenerativeAI(model=model_name(), google_api_key=api_key, max_tokens=1024)


class Conversation:
    """
    One call with one customer. send() and decide() return a dict with:
        output              the agent's reply
        intermediate_steps  tool calls made: tool, input, output
        pending             the log entry awaiting approval, or None
        error               set if something went wrong
    """

    def __init__(self, llm=None):
        self._llm = llm
        self._agent = None
        self.pending = None
        self._customer_id = None       # last one mentioned by the representative
        self._legal_escalated = False
        self._config = {"configurable": {"thread_id": uuid.uuid4().hex}}

    def _graph(self):
        # Built on first use, so a missing key is reported as a turn error
        if self._agent is None:
            self._agent = create_agent(
                model=self._llm or _build_llm(),
                tools=TOOLS,
                system_prompt=SYSTEM_PROMPT,
                middleware=[
                    NoOffersAfterLegalThreat(),
                    RetryBrokenReply(),
                    HumanInTheLoopMiddleware(interrupt_on={
                        "log_interaction": {"allowed_decisions": ["approve", "reject"]},
                    }),
                ],
                checkpointer=InMemorySaver(),
            )
        return self._agent

    def send(self, user_input: str) -> dict:
        if self.pending:
            return self._result("Confirm or cancel the pending log entry first.", [], "approval pending")
        ids = _CUSTOMER_ID.findall(user_input)
        self._customer_id = ids[-1] if ids else self._customer_id
        result = self._run({"messages": [HumanMessage(content=user_input)]})

        # Backstop: a legal threat reaches the legal team even if the model ignored
        # it or gave another reason. The model's reply is dropped, as it may
        # contain an offer.
        if any(s["tool"] == "escalate_to_supervisor" and s["input"].get("reason") == "legal_threat"
               for s in result["intermediate_steps"]):
            self._legal_escalated = True
        if mentions_legal_threat(user_input) and not self._legal_escalated:
            entry = service.escalate("legal_threat", f"Representative reported: {user_input}", self._customer_id)
            self._legal_escalated = True
            result["intermediate_steps"].append(
                {"tool": "escalate_to_supervisor", "input": {"reason": "legal_threat"}, "output": entry})
            result["output"] = (f"Escalated to the {entry['routed_to']} ({entry['escalation_id']}). "
                                "Make no retention offer and do not discuss the legal matter.")
        return result

    def decide(self, approve: bool) -> dict:
        """Approves or rejects the pending log entry."""
        if not self.pending:
            return self._result("There is nothing waiting for approval.", [], "nothing pending")
        decision = {"type": "approve"} if approve else {
            "type": "reject", "message": "The representative cancelled this log entry. Do not retry it."}
        count = len(self.pending["calls"])
        self.pending = None
        return self._run(Command(resume={"decisions": [decision] * count}))

    def _messages(self) -> list:
        return self._graph().get_state(self._config).values.get("messages", [])

    def _run(self, graph_input) -> dict:
        start = 0
        try:
            # On resume, include the tool call that was waiting
            start = len(self._messages()) - isinstance(graph_input, Command)
            state = self._graph().invoke(graph_input, self._config)
            steps, output = _summarise(state["messages"][start:])

            interrupts = state.get("__interrupt__")
            if interrupts:
                self.pending = {"calls": [a["args"] for a in interrupts[0].value["action_requests"]]}
                output = output or "Please confirm the log entry below."
            return self._result(output or "I have nothing to add. Please rephrase the question.", steps, None)
        except Exception as e:
            traceback.print_exc()
            return self._recover(start, e)

    def _recover(self, start: int, error: Exception) -> dict:
        """
        Reports a failed turn. Anything already saved is reported as saved, so
        the representative does not enter it twice.
        """
        steps = _summarise(self._messages()[start:])[0] if self._agent else []
        done = [d for d in map(_saved_action, steps) if d]
        if done:
            output = " ".join(done) + " The assistant then failed to write a reply; do not repeat this step."
        elif "RESOURCE_EXHAUSTED" in str(error) or "429" in str(error):
            output = _DAILY_LIMIT_REPLY if "PerDay" in str(error) else _BUSY_REPLY
        else:
            output = _ERROR_REPLY
        self._discard_broken_turn(note=output if done else None)
        return self._result(output, steps if done else [], str(error))

    def _discard_broken_turn(self, note: str | None = None):
        """
        A failed turn can leave a tool call unanswered, which breaks later turns.
        note tells the model what the discarded turn had already saved.
        """
        if self._agent is None:
            return
        messages = self._messages()
        while messages and not (messages[-1].type == "ai" and not messages[-1].tool_calls):
            messages = messages[:-1]
        if note:
            messages = [*messages, HumanMessage(content="(continue)"), AIMessage(content=note)]
        self._config = {"configurable": {"thread_id": uuid.uuid4().hex}}
        if messages:
            self._agent.update_state(self._config, {"messages": messages})

    def _result(self, output, steps, error) -> dict:
        return {"output": output, "intermediate_steps": steps, "pending": self.pending, "error": error}


def _summarise(messages) -> tuple[list[dict], str]:
    """Tool calls made in these messages, and the last text the model wrote."""
    steps, output = {}, ""
    for msg in messages:
        if msg.type == "ai":
            for call in msg.tool_calls:
                steps[call["id"]] = {"tool": call["name"], "input": call["args"], "output": None}
            if str(msg.text):
                output = str(msg.text)  # .text flattens Gemini's content blocks
        elif msg.type == "tool" and msg.tool_call_id in steps:
            steps[msg.tool_call_id]["output"] = msg.content
    return list(steps.values()), output


def _saved_action(step: dict) -> str | None:
    """Describes a tool call that changed the database, or None."""
    try:
        output = json.loads(step["output"])
    except (TypeError, ValueError):  # no output, or a plain-text error
        return None
    if step["tool"] == "log_interaction" and output.get("success"):
        return f"The outcome was saved ({output['log_id']})."
    if step["tool"] == "escalate_to_supervisor" and output.get("escalation_id"):
        return f"The case was escalated to the {output['routed_to']} ({output['escalation_id']})."
    return None


# Default conversation for the demo scripts
_default = Conversation()


def run_agent(user_input: str) -> dict:
    return _default.send(user_input)


def reset_conversation() -> None:
    global _default
    _default = Conversation()
