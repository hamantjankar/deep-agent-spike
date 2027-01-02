"""Runs the model's pandas code on the loaded data.

This is a stand-in for AgentCore Code Interpreter and NOT a security sandbox. It is for local spikes only:
the code runs in a separate Python process with a timeout and without the parent's environment variables
(so no AWS keys), after a simple check that rejects imports and names it should not need.
"""
import ast
import json
import os
import subprocess
import sys

ALLOWED_IMPORTS = {"pandas", "numpy", "math", "statistics", "datetime", "decimal"}
BLOCKED_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr", "help", "exit", "quit",
}
MAX_OUTPUT = 4000

# Runs in the child process. Reads {"code", "columns", "rows"} from stdin.
_RUNNER = """
import json, sys
import numpy as np
import pandas as pd
job = json.load(sys.stdin)
DF = pd.DataFrame(job["rows"], columns=job["columns"])
exec(compile(job["code"], "<run_python>", "exec"), {"DF": DF, "pd": pd, "np": np})
"""


def check(code: str) -> list[str]:
    """Problems that stop the code from running. An empty list means it may run."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"Syntax error on line {e.lineno}: {e.msg}"]
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            roots = [(node.module or "").split(".")[0]]
        else:
            roots = []
        problems += [f"Import of {r!r} is not allowed. Allowed: {sorted(ALLOWED_IMPORTS)}." for r in roots if r not in ALLOWED_IMPORTS]
        if isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            problems.append(f"{node.id!r} is not allowed.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            problems.append(f"Attribute {node.attr!r} is not allowed.")
    return sorted(set(problems))


def run(code: str, columns: list[str], rows: list[dict], timeout: int = 30) -> tuple[str | None, list[str]]:
    """(printed output, []) or (None, errors). Each run starts a new process, and importing pandas alone
    took about 9 seconds on the dev laptop, so the timeout is generous."""
    problems = check(code)
    if problems:
        return None, problems
    env = {k: os.environ[k] for k in ("SystemRoot", "PATH", "TEMP", "TMP") if k in os.environ}
    job = json.dumps({"code": code, "columns": columns, "rows": rows})
    try:
        done = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER],
            input=job, capture_output=True, text=True, timeout=timeout, env=env, encoding="utf-8",
        )
    except subprocess.TimeoutExpired:
        return None, [f"The code ran longer than {timeout} seconds."]
    if done.returncode != 0:
        last = (done.stderr.strip().splitlines() or ["The code failed."])[-1]
        return None, [f"The code failed: {last}"]
    output = done.stdout.strip()
    if not output:
        return None, ["The code printed nothing. print() the figures you need."]
    return output[:MAX_OUTPUT], []
