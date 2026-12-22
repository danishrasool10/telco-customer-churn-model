"""
Chat interface for the retention agent. Run from project root:
    streamlit run app.py

The customer panel uses only the local model. The chat also needs
GOOGLE_API_KEY in .env (or in Streamlit secrets when deployed).
"""
import os

import streamlit as st

st.set_page_config(page_title="TeleConnect retention assistant", layout="wide")

# A hosted deployment keeps settings in Streamlit secrets; copy them to the environment
try:
    for name in ("GOOGLE_API_KEY", "GOOGLE_MODEL", "MAX_MESSAGES"):
        if name in st.secrets:
            os.environ[name] = str(st.secrets[name])
except FileNotFoundError:
    pass

from agent import service  # noqa: E402
from agent.agent import Conversation  # noqa: E402  (also loads .env)

# Limits how much of the API quota one visitor to a public demo can use
MAX_MESSAGES = int(os.getenv("MAX_MESSAGES", "20"))

state = st.session_state
state.setdefault("conversation", Conversation())
state.setdefault("chat", [])
state.setdefault("sent", 0)


def show(text: str) -> None:
    st.markdown(text.replace("$", "\\$"))  # so prices are not read as LaTeX


def add_reply(result: dict) -> None:
    state.chat.append({"role": "assistant", "content": result["output"]})


st.title("TeleConnect retention assistant")
st.caption("Demo with synthetic customer data. Try TC-000124.")

with st.sidebar:
    st.header("Customer")
    customer_id = st.text_input("Customer ID", placeholder="TC-000124").strip().upper()

    if customer_id:
        try:
            c = service.get_profile(customer_id)
        except service.UnknownCustomer as e:
            st.error(str(e))
        else:
            risk = service.assess_risk(customer_id)
            st.metric("Churn risk", risk["risk_tier"].upper(),
                      f"about {risk['churn_probability']:.0%} chance of leaving",
                      delta_color="off", delta_arrow="off")
            show(f"{c['contract_type']} · {c['tenure_months']:.0f} months · "
                 f"${c['monthly_charges']:.2f}/month · satisfaction {c['satisfaction_score']:.1f}/10")

            st.subheader("What raises the risk")
            for f in risk["top_risk_factors"]:
                show(f"- {service.FEATURE_LABELS[f['feature']]}: {f['value']}")

            st.subheader("Offers, best value first")
            offers = service.offers_for(customer_id)
            for o in offers:
                value = o["expected_net_value"]
                show(f"**{o['name']}**: {o['description']}  \n"
                     f"cost ${o['estimated_cost_to_company']:.0f} · "
                     f"expected net value {'-' if value < 0 else ''}${abs(value):.0f}")
            if offers:
                if offers[0]["expected_net_value"] < 0:
                    st.caption("No offer is expected to pay for itself here.")
                st.caption("Expected value uses assumed save rates, not measured ones.")
            else:
                st.write("No offers for this customer.")

    if st.button("New call"):
        state.conversation = Conversation()
        state.chat = []
        st.rerun()

has_key = bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
if not has_key:
    st.info("Chat is off: no GOOGLE_API_KEY is set. The customer panel works without it.")

for message in state.chat:
    with st.chat_message(message["role"]):
        show(message["content"])

pending = state.conversation.pending
if pending:
    for entry in pending["calls"]:
        st.warning("Save this to the customer's record?  \n"
                   + " · ".join(f"{k.replace('_', ' ')}: {v}" for k, v in entry.items() if v))
    save, cancel, _ = st.columns([1, 1, 6])
    decision = True if save.button("Save", type="primary") else False if cancel.button("Cancel") else None
    if decision is not None:
        with st.spinner("Working..."):
            add_reply(state.conversation.decide(decision))
        st.rerun()

limit_reached = state.sent >= MAX_MESSAGES
if limit_reached:
    st.info("This demo session has reached its message limit.")

prompt = st.chat_input("e.g. TC-000124 is thinking about cancelling",
                       disabled=not has_key or bool(pending) or limit_reached)
if prompt:
    state.sent += 1
    state.chat.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        show(prompt)
    with st.spinner("Checking..."):
        add_reply(state.conversation.send(prompt))
    st.rerun()
