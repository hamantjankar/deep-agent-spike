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
