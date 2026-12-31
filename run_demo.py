"""Run a few prompts through the skeleton and print the steps and the final event."""
import json
import sys
import warnings

# Pydantic warns when it serialises our TurnContext into the graph's context field. Harmless noise.
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

from agent import build_agent, run_turn

agent = build_agent()
print("Tools the model has:", sorted(agent.nodes["tools"].bound.tools_by_name))

PROMPTS = [
    ("t1", "Hi"),
    ("t1", "What is my denial rate by payer group?"),
    ("t1", "Which payer group has the highest denied dollars?"),
    ("t2", "Show me a bar chart of Zzyzx by Facility"),
]

only = sys.argv[1:]
for thread, prompt in PROMPTS:
    if only and prompt not in only:
        continue
    print(f"\n=== [{thread}] {prompt}")
    event = run_turn(agent, prompt, thread)
    state = agent.get_state({"configurable": {"thread_id": thread}}).values
    # The tool calls of this turn only: after the last real human message.
    msgs = state["messages"]
    start = max(i for i, m in enumerate(msgs) if m.type == "human" and not m.additional_kwargs.get("gate"))
    for m in msgs[start:]:
        for call in getattr(m, "tool_calls", []) or []:
            print("   tool call:", call["name"], json.dumps(call["args"])[:110])
        if m.type == "tool" and '"ok": false' in m.text:
            print("   rejected:", m.text[:200])
    print("final:", json.dumps(event, indent=2))
