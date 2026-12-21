"""
Chat interface for the retention agent. Run from project root:
    streamlit run app.py

The customer panel uses only the local model. The chat also needs
GOOGLE_API_KEY in .env.
"""
import os

import streamlit as st

from agent.agent import run_agent  # loads .env
from agent.tools import get_retention_offers, lookup_customer, predict_churn

st.set_page_config(page_title="TeleConnect retention assistant", layout="wide")
st.title("TeleConnect retention assistant")

state = st.session_state
state.setdefault("history", [])  # full agent history, including tool results
state.setdefault("chat", [])     # what is shown on screen

with st.sidebar:
    st.header("Customer")
    customer_id = st.text_input("Customer ID", placeholder="TC-000124").strip().upper()

    if customer_id:
        profile = lookup_customer.invoke({"customer_id": customer_id})
        if not profile["found"]:
            st.error(profile["error"])
        else:
            c = profile["customer"]
            risk = predict_churn.invoke({"customer_id": customer_id})
            st.metric("Churn risk", risk["risk_tier"].upper(),
                      f"score {risk['churn_probability']:.2f}", delta_color="off", delta_arrow="off")
            st.write(f"{c['contract_type']} · {c['tenure_months']:.0f} months · "
                     f"${c['monthly_charges']:.2f}/month · satisfaction {c['satisfaction_score']:.1f}/10")

            st.subheader("What raises the risk")
            for f in risk["top_risk_factors"]:
                st.write(f"- {f['feature'].replace('_', ' ')}: {f['value']}")

            st.subheader("Eligible offers")
            offers = get_retention_offers.invoke({
                "risk_tier": risk["risk_tier"],
                "contract_type": c["contract_type"],
                "tenure_months": c["tenure_months"],
                "monthly_charges": c["monthly_charges"],
            })["offers"]
            for o in offers:
                st.write(f"**{o['name']}**: {o['description']} "
                         f"(cost ${o['estimated_cost_to_company']:.0f})")
            if not offers:
                st.write("No offers for this customer.")

    if st.button("New call"):
        state.history = []
        state.chat = []
        st.rerun()

has_key = bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
if not has_key:
    st.info("Chat is off: add GOOGLE_API_KEY to a .env file, then restart. "
            "The customer panel works without it.")

# escape $ so prices are not read as LaTeX
def show(text: str) -> None:
    st.markdown(text.replace("$", "\\$"))


for message in state.chat:
    with st.chat_message(message["role"]):
        show(message["content"])

prompt = st.chat_input("e.g. TC-000124 is thinking about cancelling", disabled=not has_key)
if prompt:
    state.chat.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        show(prompt)
    with st.chat_message("assistant"), st.spinner("Checking..."):
        result = run_agent(prompt, history=state.history)
        show(result["output"])
        if result["error"]:
            st.caption(f"Error: {result['error']}")
    state.chat.append({"role": "assistant", "content": result["output"]})
