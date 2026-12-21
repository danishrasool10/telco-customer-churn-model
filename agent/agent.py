"""
Wires the LLM (Google Gemini), tools, prompt and guardrails into a LangGraph
agent. A Conversation is one customer call.

Nothing is logged without the representative's approval: when the model calls
log_interaction the graph pauses, and Conversation.decide() resumes it.
"""
import os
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
from langchain_core.messages import HumanMessage  # noqa: E402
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
        result = self._run({"messages": [HumanMessage(content=user_input)]})

        # Backstop: a legal threat is escalated even if the model did not do it
        called = [s["tool"] for s in result["intermediate_steps"]]
        if mentions_legal_threat(user_input) and "escalate_to_supervisor" not in called:
            entry = service.escalate("legal_threat", f"Representative reported: {user_input}")
            result["intermediate_steps"].append(
                {"tool": "escalate_to_supervisor", "input": {"reason": "legal_threat"}, "output": entry})
            result["output"] = (f"Escalated to the {entry['routed_to']} ({entry['escalation_id']}). "
                                f"Make no retention offer.\n\n{result['output']}")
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

    def _run(self, graph_input) -> dict:
        try:
            graph = self._graph()
            before = len(graph.get_state(self._config).values.get("messages", []))
            state = graph.invoke(graph_input, self._config)

            messages = state["messages"]
            # On resume, include the tool call that was waiting
            start = before - 1 if isinstance(graph_input, Command) else before
            steps, output = {}, ""
            for msg in messages[start:]:
                if msg.type == "ai":
                    for call in msg.tool_calls:
                        steps[call["id"]] = {"tool": call["name"], "input": call["args"], "output": None}
                    if str(msg.text):
                        output = str(msg.text)  # .text flattens Gemini's content blocks
                elif msg.type == "tool" and msg.tool_call_id in steps:
                    steps[msg.tool_call_id]["output"] = msg.content

            interrupts = state.get("__interrupt__")
            if interrupts:
                self.pending = {"calls": [a["args"] for a in interrupts[0].value["action_requests"]]}
                output = output or "Please confirm the log entry below."
            return self._result(output, list(steps.values()), None)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._discard_broken_turn()
            return self._result(_ERROR_REPLY, [], str(e))

    def _discard_broken_turn(self):
        """A failed turn can leave a tool call unanswered, which breaks later turns."""
        if self._agent is None:
            return
        messages = self._agent.get_state(self._config).values.get("messages", [])
        while messages and not (messages[-1].type == "ai" and not messages[-1].tool_calls):
            messages = messages[:-1]
        self._config = {"configurable": {"thread_id": uuid.uuid4().hex}}
        if messages:
            self._agent.update_state(self._config, {"messages": messages})

    def _result(self, output, steps, error) -> dict:
        return {"output": output, "intermediate_steps": steps, "pending": self.pending, "error": error}


# Default conversation for the demo scripts
_default = Conversation()


def run_agent(user_input: str) -> dict:
    return _default.send(user_input)


def reset_conversation() -> None:
    global _default
    _default = Conversation()
