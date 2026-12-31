# Shell Deep Agent

A minimal Deep Agent that runs locally and talks to Claude Opus 5.5 on AWS Bedrock.
It is a learning spike, not production code.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Versions are pinned exactly in `requirements.txt` (`deepagents`, `langchain-aws`, `langchain`, `langgraph`, `boto3`).

## AWS access

Use your own AWS credentials with Bedrock access (for example the default profile, region `us-east-1`).
Temporary keys expire, so refresh them if you see `ExpiredTokenException`.
Never commit credentials, `.env` files or client data.

## Run

```powershell
.\.venv\Scripts\python.exe shell_agent.py
```

Expected: one short sentence answering the test prompt.

## CHDS-122 branch: tools and answer gate (phase 1, skeleton)

Stub catalog and stub data. No OpenMetadata or RI web services yet.

| File | What it holds |
|---|---|
| `agent.py` | The `create_deep_agent` call, the system prompt, and `run_turn` |
| `tools.py` | `find_fields`, `set_view`, `get_data`, `answer`. Each checks its input and returns `{"ok": false, "errors": [...]}` for the model to fix |
| `middleware.py` | `TurnReset` (clears last turn's draft and answer) and `AnswerGate` (the turn ends only when `answer` accepts) |
| `state.py` | Private state (`screen_draft`, `answer`) and `TurnContext` (app context the model never sees) |
| `figures.py` | The figure check: every number in an answer must appear in this turn's tool output |
| `stubs.py` | Fake catalog and data |
| `run_demo.py` | Runs four prompts and prints the tool calls and the final event |

```powershell
.\.venv\Scripts\python.exe test_figures.py
.\.venv\Scripts\python.exe run_demo.py
```

Known limits: `get_data(draft)` does not pause for the web app yet; the figure check skips whole numbers 0 to 12 and numbers the user typed.
