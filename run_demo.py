"""Run a few prompts through the skeleton and print the steps and the final event."""
import json
import sys
import warnings

# Pydantic warns when it serialises our TurnContext into the graph's context field. Harmless noise.
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

from agent import build_agent, resume_turn, run_turn
from stubs import web_app_apply

agent = build_agent()
print("Tools the model has:", sorted(agent.nodes["tools"].bound.tools_by_name))

PROMPTS = [
    ("t1", "Hi"),
    ("t1", "What is my denial rate by payer group?"),
    ("t1", "Which payer group has the highest denied dollars?"),
    ("t2", "Show me a bar chart of Zzyzx by Facility"),
    # Phase 2: catalog, values and periods.
    ("t3", "What does Denial Rate mean?"),
    ("t3", "What is my denial rate by payer?"),
    ("t3", "Which Medicare values can I filter payer group on?"),
    ("t3", "Which Facility 1 values can I filter on?"),
    ("t3", "What months does 'last quarter' cover for service month?"),
    ("t3", "What months would I get for December on service month?"),
    # Phase 3: filters, periods on the screen, export.
    ("t4", "Show denial rate by payer group for Medicaid last quarter"),
    ("t4", "Export that"),
    ("t5", "Show denied dollars by facility for Facility 1 and Facility 2"),
    ("t6", "Export the data"),
    # Phase 4: the pause, metric_by and run_python.
    ("t7", "What is the overall denial rate, and which payer group is highest?"),
    ("t7", "Show denied dollars by payer group and tell me each group's share of the total"),
    # Phase 5: skills and metric families.
    ("t8", "How are denials doing?"),
    ("t9", "Why are some write-offs negative?"),
]

only = sys.argv[1:]
for thread, prompt in PROMPTS:
    if only and prompt not in only:
        continue
    print(f"\n=== [{thread}] {prompt}")
    event = run_turn(agent, prompt, thread)
    while event["type"] == "pause":  # get_data paused: play the web app, which applies the screen and resumes
        print("   PAUSED: the screen is sent to the web app:", json.dumps(event["screen"])[:110])
        event = resume_turn(agent, thread, web_app_apply(event["screen"]))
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
