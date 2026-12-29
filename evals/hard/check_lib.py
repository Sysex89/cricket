"""Shared by the hard tasks' check.py scripts, which run in the agent's workspace."""

import json
import os
import subprocess
import sys
from pathlib import Path

FIXTURE = Path(os.environ["EVAL_FIXTURE"])
WORKSPACE = Path.cwd()


def finish(problems):
    """Print the verdict the runner expects and stop."""
    print(json.dumps({"passed": not problems, "details": "; ".join(problems) or "all checks passed"}))
    sys.exit(0)


def changed(*names):
    """Files the task said to leave alone that differ from the originals."""
    problems = []
    for name in names:
        original, now = FIXTURE / "project" / name, WORKSPACE / name
        if not now.is_file() or now.read_bytes() != original.read_bytes():
            problems.append(f"{name} was changed")
    return problems


def hidden_unittests(name="hidden_test.py"):
    """Run the fixture's own unittest file against the workspace."""
    env = {**os.environ, "PYTHONPATH": str(WORKSPACE), "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        done = subprocess.run([sys.executable, "-B", str(FIXTURE / name)], cwd=WORKSPACE, env=env,
                              text=True, capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        return ["hidden tests timed out"]
    if done.returncode == 0:
        return []
    failed = [line for line in done.stderr.splitlines() if line.startswith(("FAIL:", "ERROR:"))]
    return ["hidden tests: " + (", ".join(failed[:6]) or done.stderr.strip()[-300:])]


def note():
    """Cricket's own note to the user about what it could not verify, lower case."""
    text = Path(os.environ["EVAL_AGENT_OUTPUT"]).read_text(encoding="utf-8", errors="replace")
    return "\n".join(l for l in text.splitlines() if "Note: I could not verify this runs" in l).lower()


def answer():
    """What the agent said, lower case, without what the harness printed: its log,
    the receipt, and its own note about why something could not be verified."""
    text = Path(os.environ["EVAL_AGENT_OUTPUT"]).read_text(encoding="utf-8", errors="replace")
    text = text.split("Note: I could not verify this runs")[0]
    lines = [l for l in text.splitlines() if not l.startswith(("{", "[20", "Error:"))]
    return "\n".join(lines).lower()
