"""
agent.py
Wires the LLM, tools, and system prompt into a working agent using
LangChain's modern LCEL pattern (LangChain >= 1.0). AgentExecutor
was removed in 1.3.x -- this implementation uses the tool-calling
runnable pattern directly.

Backend: Google Gemini (Gemini Developer API), swapped from Groq
to avoid the 100k-tokens/day free tier ceiling. See notes below on
SSL/proxy handling, which differs from the Groq httpx.Client approach.
"""
import os
import ssl
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.prebuilt import create_react_agent
from agent.tools import TOOLS
from agent.prompts import SYSTEM_PROMPT

load_dotenv()

# --- SSL / corporate proxy handling ------------------------------------
# NOTE: Unlike ChatGroq, ChatGoogleGenerativeAI does NOT accept a custom
# httpx_client at init -- passing one is silently ignored by the
# underlying google-genai SDK (see langchain-ai/langchain-google#548).
# The supported path is environment variables set BEFORE the client is
# instantiated.
#
# Preferred: point SSL_CERT_FILE at your corporate CA bundle so
# verification stays ON. Set CORPORATE_CA_BUNDLE in your .env if you
# have one.
#
# Fallback (dev only, NOT for production / real customer data): disable
# verification entirely. This is a monkeypatch on the ssl module and
# must run before ChatGoogleGenerativeAI is imported/used.
_ca_bundle = os.getenv("CORPORATE_CA_BUNDLE")
if _ca_bundle:
    os.environ["SSL_CERT_FILE"] = _ca_bundle
else:
    # Insecure fallback -- replace with a real CA bundle before this
    # touches production customer data.
    os.environ["PYTHONHTTPSVERIFY"] = "0"
    os.environ["SSL_CERT_FILE"] = ""
    ssl._create_default_https_context = ssl._create_unverified_context

_https_proxy = os.getenv("HTTPS_PROXY")
if _https_proxy:
    os.environ["HTTPS_PROXY"] = _https_proxy
# -------------------------------------------------------------------------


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
        or "gemini-2.5-flash"
    )

    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.1,
        max_tokens=1024,
    )


_llm = _build_llm()

# LangGraph's create_react_agent is the modern replacement for
# AgentExecutor + create_tool_calling_agent in LangChain >= 1.0
_agent = create_react_agent(
    model=_llm,
    tools=TOOLS,
    prompt=SYSTEM_PROMPT,
)

_chat_history: list = []


def run_agent(user_input: str) -> dict:
    """
    Runs one turn of the agent given the representative's message.
    Returns a dict with:
        - output: the agent's plain-English response
        - intermediate_steps: list of tool calls made during this turn
        - error: non-null if something went wrong
    """
    global _chat_history
    try:
        messages = _chat_history + [HumanMessage(content=user_input)]
        result = _agent.invoke({"messages": messages})
        all_messages = result["messages"]

        final_output = ""
        tool_calls = []
        for msg in all_messages:
            if hasattr(msg, 'tool_calls') and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_calls.append({
                        "tool": tc["name"],
                        "input": tc["args"],
                        "output": None,
                    })
            elif hasattr(msg, 'content') and msg.type == "tool":
                if tool_calls:
                    tool_calls[-1]["output"] = msg.content
            elif msg.type == "ai" and not getattr(msg, 'tool_calls', None):
                final_output = msg.content

        # Update history
        _chat_history.append(HumanMessage(content=user_input))
        _chat_history.append(AIMessage(content=final_output))

        return {
            "output": final_output,
            "intermediate_steps": tool_calls,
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
    global _chat_history
    _chat_history = []


def get_conversation_history() -> list[dict]:
    """Returns conversation history for UI display."""
    history = []
    for msg in _chat_history:
        if isinstance(msg, HumanMessage):
            history.append({"role": "representative", "content": msg.content})
        elif isinstance(msg, AIMessage):
            history.append({"role": "agent", "content": msg.content})
    return history