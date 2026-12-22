from agent.agent import run_agent, reset_conversation

reset_conversation()
result = run_agent("I have customer TC-000124 on the line, they're thinking about cancelling")

print("=== AGENT RESPONSE ===")
print(result["output"])

print("\n=== TOOLS CALLED ===")
for step in result["intermediate_steps"]:
    print(f"Tool: {step['tool']}")
    print(f"Input: {step['input']}")
    print()

if result["error"]:
    print("ERROR:", result["error"])
