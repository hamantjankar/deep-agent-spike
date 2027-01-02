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

## CHDS-122 branch: tools and answer gate (phases 1 to 5)

Sample catalog and sample data. No OpenMetadata or RI web services yet.

| File | What it holds |
|---|---|
| `agent.py` | The `create_deep_agent` call, the system prompt, `run_turn` (returns a final or a pause event) and `resume_turn` |
| `tools.py` | `find_fields`, `describe_field`, `fields_on_sheet`, `list_metric_families`, `search_values`, `resolve_period`, `set_view`, `set_filters`, `open_export`, `get_data`, `metric_by`, `run_python`, `answer`. Each checks its input and returns `{"ok": false, "errors": [...]}` for the model to fix |
| `middleware.py` | `TurnReset` (clears last turn's draft, answer and lookups) and `AnswerGate` (the turn ends only when `answer` accepts) |
| `state.py` | Private state (`screen_draft`, `answer`, `values_seen`, `periods_seen`, `data`) and `TurnContext` (app context the model never sees) |
| `catalog.py` | Field lookup by name, label or synonym; ambiguous terms return every candidate. `CATALOG_FILE` points at a real dictionary kept outside the repo |
| `families.py` | Metric families (topic, sheet, measures, dimensions, default period). `FAMILIES_FILE` points at a real list kept outside the repo |
| `skills/` | Playbooks the agent reads only when a question matches: `denial-analysis`, `rcm-terms`, `monthly-change`. The prompt holds each skill's name and one line; `read_file` loads the rest |
| `values.py` | Value search: an exact match wins, several partial matches are reported as ambiguous |
| `periods.py` | Turns "last quarter", "March", "2024" and similar into months; the current month is always left out |
| `figures.py` | The figure check: every number in an answer must appear in this turn's tool output |
| `sandbox.py` | Runs the model's pandas code in a child process (timeout, no environment variables, imports and names checked). A local stand-in for AgentCore Code Interpreter, not a security sandbox |
| `stubs.py` | Fake data, and a fake web app that answers a pause with its data request |
| `catalog_sample.json`, `values_sample.json` | Made-up fields and values for the demo |
| `run_demo.py` | Runs prompts and prints the tool calls and the final event |

```powershell
.\.venv\Scripts\python.exe test_figures.py
.\.venv\Scripts\python.exe test_phase2.py
.\.venv\Scripts\python.exe test_phase3.py
.\.venv\Scripts\python.exe test_phase4.py
.\.venv\Scripts\python.exe test_phase5.py
.\.venv\Scripts\python.exe run_demo.py
```

Skills: `agent.py` routes `/skills/` to the `skills/` folder (read only: the model has `read_file` and no write tool) and passes `skills=["/skills/"]`. Each `SKILL.md` needs `name` (the folder name) and `description` in YAML front matter; a description with a colon in it is invalid YAML and the skill is skipped, so `test_phase5.py` parses them. Do not list `read_file` in the harness profile's hidden tools: the model then cannot load any skill.

`test_phase4.py` runs the whole agent with a scripted model, so it needs no AWS.

How the pause works: `get_data("draft")` calls `interrupt()` with the staged screen, and `run_turn` returns `{"type": "pause", "screen": ...}`. The web app applies the screen, reloads, and the caller resumes with `resume_turn(agent, thread_id, data_request)`. The tool then checks that the request matches the draft (a mismatch goes back to the model), and loads the data for `run_python` and `metric_by`. `get_data` returns the columns and row count, not the rows. `get_data("screen")` uses `TurnContext.screen_request` and does not pause.

The screen draft holds a view, filters, a period and an export flag. `set_filters` accepts only values that `search_values` returned and months that `resolve_period` returned in the same turn. `open_export` needs a staged view or data on screen.

Known limits: the data, catalog, values and families are samples, so OpenMetadata and the RI web services are still to do (they need an access token and URLs); the sample data has no months, so `monthly-change` cannot run on it; the data request format is a stand-in for the real one; `metric_by` has a fake overall figure and only for an unfiltered table; the data is kept in the checkpoint state, which is fine for sample rows only; sample data does not change with the period, and a filter only narrows the rows when it is on the grouped dimension; the figure check skips whole numbers 0 to 12 and numbers the user typed.
