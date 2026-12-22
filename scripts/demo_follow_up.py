# Run from project root: python -m scripts.demo_follow_up
from agent.agent import run_agent, reset_conversation

reset_conversation()
result1 = run_agent("Customer TC-000124 is thinking about cancelling")
print("TURN 1 TOOLS:", [s["tool"] for s in result1["intermediate_steps"]])

result2 = run_agent("The customer accepted the Annual Plan Switch Bonus offer")
print("TURN 2 RESPONSE:", result2["output"])
print("TURN 2 TOOLS:", [s["tool"] for s in result2["intermediate_steps"]])
