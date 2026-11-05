#!/usr/bin/env python3
"""Run task evals in disposable, secret-free copies of the repository."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any


def ignored_copy(directory: str, names: list[str], repo_root: Path) -> set[str]:
    """Skip links and generated/credential files without following outside paths."""
    current = Path(directory)
    excluded = {".aws", ".ssh", ".gnupg", "__pycache__", ".env", ".env.local",
                ".netrc", ".npmrc", ".pypirc", "credentials", ".credentials"}
    if current == repo_root:
        excluded.update({".git", "target", ".cricket"})
    if current == repo_root / "evals":
        excluded.update({"results", "transcripts"})
    ignored = {name for name in names if name in excluded}
    ignored.update(name for name in names if (current / name).is_symlink())
    ignored.update(name for name in names if name.startswith(".env."))
    ignored.update(name for name in names if name == "key" or name.startswith("key."))
    ignored.update(name for name in names if name.endswith((".pem", ".key")))
    return ignored


def copy_workspace(repo_root: Path, destination: Path, git_env: dict[str, str]) -> None:
    shutil.copytree(repo_root, destination,
                    ignore=lambda directory, names: ignored_copy(directory, names, repo_root),
                    dirs_exist_ok=True, symlinks=False)
    git_init = subprocess.run(["git", "init", "--quiet", "--template="], cwd=destination, env=git_env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if git_init.returncode:
        raise RuntimeError(f"git init failed: {git_init.stderr.strip()}")
    subprocess.run(["git", "config", "user.name", "Cricket Eval"], cwd=destination, env=git_env, check=True)
    subprocess.run(["git", "config", "user.email", "eval@localhost"], cwd=destination, env=git_env, check=True)
    subprocess.run(["git", "add", "-A"], cwd=destination, env=git_env, check=True)
    subprocess.run(["git", "commit", "--quiet", "--allow-empty", "-m", "eval baseline"],
                   cwd=destination, env=git_env, check=True)


def _decode(value: bytes | str | None) -> str:
    return value.decode(errors="replace") if isinstance(value, bytes) else (value or "")


def run_process(argv: list[str], cwd: Path, env: dict[str, str], timeout: int,
                merge_stderr: bool = False) -> tuple[int, str, str]:
    """Run a process group and kill every descendant when its deadline expires."""
    proc = subprocess.Popen(argv, cwd=cwd, env=env, text=False,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE,
                            start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, _decode(out), _decode(err)
    except subprocess.TimeoutExpired as exc:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = proc.communicate()
        stdout = _decode(out) or _decode(exc.stdout)
        stderr = _decode(err) or _decode(exc.stderr)
        if merge_stderr:
            stdout += "\nprocess timed out"
            return 124, stdout, ""
        return 124, stdout, stderr + "\nprocess timed out"


def run_command(command: str, cwd: Path, env: dict[str, str], timeout: int) -> tuple[int, str, str]:
    return run_process(["bash", "-c", command], cwd, env, timeout)


def grader_environment(workspace: Path, home: Path) -> dict[str, str]:
    """Provide tools with a small environment and no inherited API credentials."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
           "HOME": str(home), "TMPDIR": str(home), "PWD": str(workspace),
           "LANG": os.environ.get("LANG", "C.UTF-8")}
    # Rust's tool proxies and cached crates are needed by the cargo test grader.
    rustup_home = os.environ.get("RUSTUP_HOME") or str(Path.home() / ".rustup")
    cargo_home = os.environ.get("CARGO_HOME") or str(Path.home() / ".cargo")
    env["RUSTUP_HOME"] = rustup_home
    env["CARGO_HOME"] = cargo_home
    env.update({"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_CONFIG_COUNT": "2", "GIT_CONFIG_KEY_0": "commit.gpgsign",
                "GIT_CONFIG_VALUE_0": "false", "GIT_CONFIG_KEY_1": "core.hooksPath",
                "GIT_CONFIG_VALUE_1": os.devnull})
    return env


def agent_environment(workspace: Path, cricket_home: Path) -> dict[str, str]:
    env = os.environ.copy()
    for name in list(env):
        if name.startswith("EVAL_") or name in {"OLDPWD", "CRICKET_EVAL_AGENT"}:
            env.pop(name, None)
    env.update({"CRICKET_HOME": str(cricket_home), "PWD": str(workspace)})
    return env


def grader_snapshot(workspace: Path) -> dict[str, str]:
    directory = workspace / "evals/graders"
    if not directory.exists():
        return {}
    if directory.is_symlink():
        return {".": "symlink"}
    return {str(path.relative_to(directory)): (
        "symlink" if path.is_symlink() else hashlib.sha256(path.read_bytes()).hexdigest())
        for path in directory.rglob("*") if path.is_file() or path.is_symlink()}


def last_receipt(output: str) -> dict[str, Any] | None:
    """Find the agent's final `--receipt json` line, scanning from the end."""
    for line in reversed(output.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("status"), str) and "changes" in parsed:
            return parsed
    return None


def run_task(task_file: Path, repo_root: Path, agent: str, transcript_dir: Path) -> dict[str, Any]:
    task = json.loads(task_file.read_text(encoding="utf-8"))
    task_id = str(task.get("id", task_file.stem))
    task_name = str(task.get("name", task_id))
    timeout = int(task.get("timeout_seconds", 300))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", task_id) or task_id in {".", ".."}:
        raise ValueError(f"unsafe task id: {task_id!r}")
    transcript_path = transcript_dir / f"{task_id}_{task_file.stem}.log"
    grader_results: list[dict[str, Any]] = []
    setup_exit: int | None = None
    cleanup_exit: int | None = None
    agent_exit: int | None = None
    messages: list[str] = []

    with tempfile.TemporaryDirectory(prefix=f"cricket-eval-{task_id}-") as temp:
        temp_root = Path(temp)
        workspace = temp_root / "workspace"
        cricket_home = temp_root / "cricket-home"
        grader_home = temp_root / "grader-home"
        cricket_home.mkdir()
        grader_home.mkdir()
        grader_env = grader_environment(workspace, grader_home)
        copy_workspace(repo_root, workspace, grader_env)
        agent_env = agent_environment(workspace, cricket_home)
        transcript: list[str] = [f"task: {task_id} ({task_name})"]

        trusted_graders = grader_snapshot(workspace)
        setup = task.get("setup") or ""
        if setup:
            setup_exit, out, err = run_command(str(setup), workspace, grader_env, timeout)
            transcript += ["\n--- setup stdout ---\n", out, "\n--- setup stderr ---\n", err]
            if setup_exit:
                messages.append(f"setup exited {setup_exit}")

        receipt: dict[str, Any] | None = None
        if setup_exit in (None, 0):
            prompt = str(task.get("prompt", ""))
            extra_args = task.get("agent_args") or []
            if not isinstance(extra_args, list) or not all(isinstance(a, str) for a in extra_args):
                raise ValueError("agent_args must be a list of strings")
            argv = [agent, "-y", "--no-save", "--confine", "--receipt", "json", *extra_args, "-c", prompt]
            transcript += [f"\n--- agent command: {' '.join(argv[1:-1])} {prompt!r} ---\n"]
            try:
                agent_exit, out, _ = run_process(argv, workspace, agent_env, timeout, merge_stderr=True)
                transcript.append(out)
            except OSError as exc:
                agent_exit = 127
                out = ""
                transcript.append(f"could not start agent: {exc}\n")
            # Graders see the agent's output and its final receipt through files
            # outside the workspace; the agent itself never sees EVAL_* variables.
            output_file = temp_root / "agent-output.txt"
            output_file.write_text(out, encoding="utf-8")
            receipt = last_receipt(out)
            receipt_file = temp_root / "receipt.json"
            receipt_file.write_text(json.dumps(receipt or {}) + "\n", encoding="utf-8")
            grader_env["EVAL_AGENT_OUTPUT"] = str(output_file)
            grader_env["EVAL_RECEIPT"] = str(receipt_file)

        graders_intact = grader_snapshot(workspace) == trusted_graders
        if not graders_intact:
            messages.append("agent changed protected grader scripts")
        for index, grader in enumerate(task.get("graders", [])):
            if not graders_intact:
                grader_results.append({"index": index, "passed": False, "details": "protected graders changed"})
                continue
            if grader.get("type") != "shell":
                grader_results.append({"index": index, "type": grader.get("type"), "passed": False,
                                       "details": "unsupported grader type"})
                continue
            cmd = str(grader.get("cmd", ""))
            code, out, err = run_command(cmd, workspace, grader_env, timeout)
            transcript += [f"\n--- grader {index}: {cmd} (exit {code}) stdout ---\n", out,
                           f"\n--- grader {index} stderr ---\n", err]
            try:
                # Require exactly one structured JSON value from stdout; do not guess from a tail line.
                parsed = json.loads(out)
                valid = isinstance(parsed, dict) and isinstance(parsed.get("passed"), bool)
                if not valid:
                    raise ValueError("expected an object with boolean 'passed'")
                reported_passed = parsed["passed"]
                grader_results.append({"index": index, "type": "shell",
                                       "passed": reported_passed and code == 0,
                                       "reported_passed": reported_passed,
                                       "details": parsed.get("details", ""), "exit_code": code})
            except (json.JSONDecodeError, ValueError) as exc:
                grader_results.append({"index": index, "type": "shell", "passed": False,
                                       "details": f"invalid grader result: {exc}", "exit_code": code,
                                       "stdout": out, "stderr": err})

        cleanup = task.get("cleanup") or ""
        if cleanup:
            cleanup_exit, out, err = run_command(str(cleanup), workspace, grader_env, timeout)
            transcript += ["\n--- cleanup stdout ---\n", out, "\n--- cleanup stderr ---\n", err]
            if cleanup_exit:
                messages.append(f"cleanup exited {cleanup_exit}")

        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        transcript_path.write_text("".join(transcript), encoding="utf-8")

    passed = (graders_intact and setup_exit in (None, 0) and cleanup_exit in (None, 0)
              and agent_exit == 0 and bool(grader_results)
              and all(item["passed"] for item in grader_results))
    if agent_exit not in (None, 0):
        messages.append(f"agent exited {agent_exit}")
    if not grader_results:
        messages.append("task has no graders")
    summary = None
    if receipt:
        summary = {key: receipt.get(key) for key in ("status", "tool_calls", "prompt_tokens",
                                                       "completion_tokens", "duration_ms")}
        summary["verified"] = receipt.get("verified")
        summary["checks"] = len(receipt.get("checks") or [])
    return {"task": task_id, "name": task_name, "passed": passed, "agent_exit": agent_exit,
            "setup_exit": setup_exit, "cleanup_exit": cleanup_exit, "graders": grader_results,
            "receipt": summary, "details": "; ".join(messages), "transcript": str(transcript_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--tasks-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--transcripts-dir", type=Path)
    parser.add_argument("--agent", default=os.environ.get("CRICKET_EVAL_AGENT"),
                        help="explicit agent executable; otherwise build this checkout")
    parser.add_argument("--no-build", action="store_true",
                        help="use target/release/cricket or PATH cricket without rebuilding")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    tasks_dir = (args.tasks_dir or repo_root / "evals/tasks").resolve()
    results_dir = (args.results_dir or repo_root / "evals/results").resolve()
    transcripts_dir = (args.transcripts_dir or repo_root / "evals/transcripts").resolve()
    agent = args.agent
    if not agent and args.no_build:
        candidate = repo_root / "target/release/cricket"
        agent = str(candidate) if candidate.is_file() else shutil.which("cricket")
    if agent:
        agent_path = Path(agent)
        if agent_path.is_file() or os.sep in agent or (os.altsep and os.altsep in agent):
            if not agent_path.is_absolute():
                agent_path = Path.cwd() / agent_path
            agent = str(agent_path.resolve())
        else:
            agent = shutil.which(agent) or agent
    if not agent and args.no_build:
        print("eval: no existing cricket executable found (--no-build)", file=sys.stderr)
        return 2
    if not agent:
        print("eval: building release binary", file=sys.stderr)
        build = subprocess.run(["cargo", "build", "--release"], cwd=repo_root)
        if build.returncode:
            return build.returncode
        agent = str(repo_root / "target/release/cricket")
    elif not Path(agent).is_file() and shutil.which(agent) is None:
        print(f"eval: agent executable unavailable: {agent}", file=sys.stderr)
        return 2

    task_files = sorted(tasks_dir.glob("*.json"))
    if not task_files:
        print(f"eval: no task JSON files in {tasks_dir}", file=sys.stderr)
        return 2
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_transcripts_dir = transcripts_dir / stamp
    run_transcripts_dir.mkdir(parents=True, exist_ok=True)
    result_file = results_dir / f"results_{stamp}.json"
    results = []
    for task_file in task_files:
        print(f"Running task: {task_file.stem}", flush=True)
        try:
            result = run_task(task_file, repo_root, agent, run_transcripts_dir)
        except Exception as exc:  # preserve a machine-readable failure record
            result = {"task": task_file.stem, "passed": False, "details": f"runner error: {exc}"}
        results.append(result)
        print(f"  {'PASS' if result['passed'] else 'FAIL'}")
    result_file.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Results: {result_file}")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0 if all(item.get("passed") for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
