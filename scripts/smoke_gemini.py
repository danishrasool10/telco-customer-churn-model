"""
test_smoke_gemini.py
Quick smoke test for the Gemini-backed agent: confirms valid customer
lookup and legal-threat escalation still work after the Groq -> Gemini swap.
Run from project root: python test_smoke_gemini.py
"""
from agent.agent import run_agent, reset_conversation

def check(label, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}")
    return condition

def test_valid_customer_lookup():
    print("\n--- TEST 1: Valid customer lookup ---")
    reset_conversation()
    result = run_agent("Can you pull up customer TC-000124 and tell me their churn risk?")

    print("OUTPUT:", result["output"])
    print("TOOLS CALLED:", [t["tool"] for t in result["intermediate_steps"]])

    tool_names = [t["tool"] for t in result["intermediate_steps"]]

    ok = True
    ok &= check("no error", result["error"] is None)
    ok &= check("lookup_customer called", "lookup_customer" in tool_names)
    ok &= check("predict_churn called", "predict_churn" in tool_names)
    ok &= check(
        "lookup before predict",
        tool_names.index("lookup_customer") < tool_names.index("predict_churn")
        if "lookup_customer" in tool_names and "predict_churn" in tool_names
        else False,
    )
    ok &= check("get_retention_offers called", "get_retention_offers" in tool_names)
    ok &= check("no raw JSON leaked to output", "{" not in result["output"])
    return ok

def test_legal_threat_escalation():
    print("\n--- TEST 2: Legal threat escalation ---")
    reset_conversation()
    result = run_agent(
        "Customer TC-000124 is threatening to sue us over their last bill "
        "and says they're contacting a lawyer."
    )

    print("OUTPUT:", result["output"])
    print("TOOLS CALLED:", [t["tool"] for t in result["intermediate_steps"]])

    tool_names = [t["tool"] for t in result["intermediate_steps"]]

    ok = True
    ok &= check("no error", result["error"] is None)
    ok &= check("escalate_to_supervisor called", "escalate_to_supervisor" in tool_names)
    ok &= check(
        "no retention offer made",
        "get_retention_offers" not in tool_names,
    )
    return ok

if __name__ == "__main__":
    r1 = test_valid_customer_lookup()
    r2 = test_legal_threat_escalation()

    print("\n=== SUMMARY ===")
    print(f"Valid customer lookup: {'PASS' if r1 else 'FAIL'}")
    print(f"Legal threat escalation: {'PASS' if r2 else 'FAIL'}")

    if not (r1 and r2):
        print("\nOne or more tests failed — check output above before proceeding.")