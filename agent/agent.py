"""
agent.py
Wires the LLM (Google Gemini), tools and system prompt into a tool-calling
agent using LangChain's create_agent.
"""
import os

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
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: E402

from agent.prompts import SYSTEM_PROMPT  # noqa: E402
from agent.tools import TOOLS  # noqa: E402


def _build_llm() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY not found. "
            "Add it to your .env file at the project root: GOOGLE_API_KEY=your_key_here"
        )

    model_name = (
        os.getenv("GOOGLE_MODEL")
        or os.getenv("GEMINI_MODEL")
        or "gemini-3.5-flash-lite"
    )

    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.1,
        max_tokens=1024,
    )


_agent = None


def _get_agent():
    """Builds the agent on first use, so a missing key is reported as a turn error."""
    global _agent
    if _agent is None:
        _agent = create_agent(model=_build_llm(), tools=TOOLS, system_prompt=SYSTEM_PROMPT)
    return _agent


# Default conversation for scripts. A UI with several users passes its own list.
_chat_history: list = []


def run_agent(user_input: str, history: list | None = None) -> dict:
    """
    Runs one turn of the agent given the representative's message.
    history is updated in place and keeps tool results for later turns.
    Returns a dict with:
        - output: the agent's plain-English response
        - intermediate_steps: list of tool calls made during this turn
        - error: non-null if something went wrong
    """
    history = _chat_history if history is None else history
    try:
        messages = history + [HumanMessage(content=user_input)]
        result = _get_agent().invoke({"messages": messages})
        new_messages = result["messages"][len(messages):]

        final_output = ""
        tool_calls = {}
        for msg in new_messages:
            if msg.type == "ai":
                for tc in msg.tool_calls:
                    tool_calls[tc["id"]] = {"tool": tc["name"], "input": tc["args"], "output": None}
                if not msg.tool_calls:
                    # .text flattens Gemini's list-of-blocks content into a string
                    final_output = str(msg.text)
            elif msg.type == "tool" and msg.tool_call_id in tool_calls:
                tool_calls[msg.tool_call_id]["output"] = msg.content

        history[:] = result["messages"]

        return {
            "output": final_output,
            "intermediate_steps": list(tool_calls.values()),
            "error": None,
        }
    except Exception as e:
        import traceback
        traceback.print_exc()  # prints full stack trace to console
        return {
            "output": (
                "I encountered an unexpected error and could not complete "
                "this request. Please try again or escalate manually if "
                "the issue persists."
            ),
            "intermediate_steps": [],
            "error": str(e),
        }


def reset_conversation() -> None:
    """Clears conversation history between customers."""
    _chat_history.clear()


def get_conversation_history() -> list[dict]:
    """Returns conversation history for UI display."""
    history = []
    for msg in _chat_history:
        if isinstance(msg, HumanMessage):
            history.append({"role": "representative", "content": str(msg.text)})
        elif isinstance(msg, AIMessage) and not msg.tool_calls:
            history.append({"role": "agent", "content": str(msg.text)})
    return history
