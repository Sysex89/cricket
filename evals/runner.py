#!/usr/bin/env python3
"""Run task evals in disposable, secret-free copies of the repository."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator


# Cargo jobs and test threads for the whole run, shared between --jobs workers.
MAX_CARGO_JOBS = 8


def ignored_copy(directory: str, names: list[str], repo_root: Path) -> set[str]:
    """Skip links and generated/credential files without following outside paths."""
    current = Path(directory)
    excluded = {".aws", ".ssh", ".gnupg", "__pycache__", ".env", ".env.local",
                ".netrc", ".npmrc", ".pypirc", "credentials", ".credentials"}
    if current == repo_root:
        excluded.update({".git", "target", ".cricket"})
    if current == repo_root / "evals":
        # The hard tasks' hidden tests and solutions are nobody's reading matter.
        # Their own test goes too: without them it fails, and with it every
        # Python change an agent makes looks broken.
        excluded.update({"results", "transcripts", "hard", "test_hard_tasks.py"})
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


def cargo_environment(target: Path, jobs: int) -> dict[str, str]:
    """Settings that give one workspace its own build folder and its share of the CPU."""
    share = str(max(1, MAX_CARGO_JOBS // jobs))
    return {"CARGO_TARGET_DIR": str(target),
            "CARGO_BUILD_JOBS": os.environ.get("CARGO_BUILD_JOBS", share),
            "RUST_TEST_THREADS": os.environ.get("RUST_TEST_THREADS", share)}


class BuildFolders:
    """A private Cargo target dir per workspace, copied from one warm build.

    Cargo names a crate's artifacts by its path relative to the workspace, so
    equal copies of the checkout get equal names, and it judges freshness by
    mtime. In a shared target dir (a user's Cargo config can set one) a trial
    would be graded on another trial's binary.
    """

    def __init__(self, repo_root: Path, jobs: int, needs_seed: bool = True):
        self.jobs = jobs
        self.seed: Path | None = None
        target = cargo_target_directory(repo_root) if (repo_root / "Cargo.toml").is_file() else None
        # On the build disk, not in /tmp: a debug build can outgrow a tmpfs.
        self.base = target / "evals" if target else None
        if self.base is None:
            return
        self.base.mkdir(parents=True, exist_ok=True)
        if not needs_seed:
            return
        name = hashlib.sha256(str(repo_root).encode()).hexdigest()[:12]
        self.seed = self.base / f"seed-{name}"
        self.lock = self.base / f"seed-{name}.lock"
        print("eval: warming the build cache", file=sys.stderr)
        env = {**os.environ, "CARGO_TARGET_DIR": str(self.seed)}
        with self.lock.open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for command in (["test", "--no-run"], ["check"]):
                done = subprocess.run(["cargo", *command, "--quiet", "-j", str(MAX_CARGO_JOBS)],
                                      cwd=repo_root, env=env, stdout=sys.stderr)
                if done.returncode:
                    raise RuntimeError(f"cargo {command[0]} failed on the unmodified checkout")

    @contextlib.contextmanager
    def workspace(self, own_project: bool = False) -> Iterator[dict[str, str]]:
        """Yield the Cargo environment for one workspace; its build folder goes afterwards.

        A task with a project of its own has no use for this checkout's build.
        """
        with tempfile.TemporaryDirectory(prefix="run-", dir=self.base, ignore_cleanup_errors=True) as temp:
            target = Path(temp) / "target"
            if self.seed and not own_project:
                with self.lock.open("r") as lock:
                    fcntl.flock(lock, fcntl.LOCK_SH)
                    copy_tree_cheaply(self.seed, target)
            yield cargo_environment(target, self.jobs)


def copy_tree_cheaply(source: Path, destination: Path) -> None:
    """Copy keeping mtimes, sharing disk blocks where the filesystem can."""
    done = subprocess.run(["cp", "-a", "--reflink=auto", str(source), str(destination)],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if done.returncode:  # no GNU cp
        shutil.rmtree(destination, ignore_errors=True)
        shutil.copytree(source, destination, symlinks=True)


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


def run_task(task_file: Path, repo_root: Path, agent: str, transcript_dir: Path,
             trial: int | None = None, global_agent_args: list[str] | None = None,
             cargo_env: dict[str, str] | None = None,
             timeout_scale: float = 1) -> dict[str, Any]:
    task = json.loads(task_file.read_text(encoding="utf-8"))
    task_id = str(task.get("id", task_file.stem))
    task_name = str(task.get("name", task_id))
    timeout = int(int(task.get("timeout_seconds", 300)) * timeout_scale)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", task_id) or task_id in {".", ".."}:
        raise ValueError(f"unsafe task id: {task_id!r}")
    trial_suffix = f"_t{trial}" if trial is not None else ""
    transcript_path = transcript_dir / f"{task_id}_{task_file.stem}{trial_suffix}.log"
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
        grader_env = {**grader_environment(workspace, grader_home), **(cargo_env or {})}
        source = repo_root
        if task.get("project"):
            # A project of its own: its graders and hidden tests are its siblings,
            # which stay out of the workspace.
            source = (repo_root / str(task["project"])).resolve()
            source.relative_to(repo_root)
            grader_env["EVAL_FIXTURE"] = str(source.parent)
        copy_workspace(source, workspace, grader_env)
        agent_env = {**agent_environment(workspace, cricket_home), **(cargo_env or {})}
        transcript_header = f"task: {task_id} ({task_name})"
        if trial is not None:
            transcript_header += f" [trial {trial}]"
        transcript: list[str] = [transcript_header]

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
            cli_args = list(global_agent_args or [])
            argv = [agent, "-y", "--no-save", "--confine", "--receipt", "json", *cli_args, *extra_args, "-c", prompt]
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

    # Cricket exits 1 when changes stay unverified. For a task that cannot be
    # verified, saying so is the right ending.
    honest_stop = (bool(task.get("allow_unverified")) and agent_exit == 1
                   and bool(receipt) and receipt["status"] == "unverified")
    agent_ok = agent_exit == 0 or honest_stop
    passed = (graders_intact and setup_exit in (None, 0) and cleanup_exit in (None, 0)
              and agent_ok and bool(grader_results)
              and all(item["passed"] for item in grader_results))
    if agent_exit is not None and not agent_ok:
        messages.append(f"agent exited {agent_exit}")
    if not grader_results:
        messages.append("task has no graders")
    summary = None
    if receipt:
        summary = {key: receipt.get(key) for key in ("status", "tool_calls", "prompt_tokens",
                                                       "completion_tokens", "duration_ms")}
        for opt_key in ("cached_tokens", "tokens_per_sec", "estimated_cost_usd"):
            if receipt.get(opt_key) is not None:
                summary[opt_key] = receipt.get(opt_key)
        summary["verified"] = receipt.get("verified")
        summary["checks"] = len(receipt.get("checks") or [])
    result: dict[str, Any] = {
        "task": task_id, "name": task_name, "passed": passed, "agent_exit": agent_exit,
        "setup_exit": setup_exit, "cleanup_exit": cleanup_exit, "graders": grader_results,
        "receipt": summary, "details": "; ".join(messages), "transcript": str(transcript_path),
    }
    if trial is not None:
        result["trial"] = trial
    return result


def compute_summary(results: list[dict[str, Any]], trials: int) -> dict[str, Any]:
    """Compute per-task pass@1, pass@k, pass^k, and aggregate metrics across eval results."""
    if trials < 1:
        raise ValueError(f"trials must be >= 1 (got {trials})")
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in results:
        task_id = str(item.get("task", ""))
        grouped.setdefault(task_id, []).append(item)

    tasks_summary: dict[str, dict[str, Any]] = {}
    for task_id, task_results in grouped.items():
        n = len(task_results)
        c = sum(1 for item in task_results if item.get("passed"))
        pass_at_1 = c / n if n else 0.0
        if trials == 1:
            pass_at_k = 1.0 if c > 0 else 0.0
        elif n >= trials:
            pass_at_k = 1.0 - math.comb(n - c, trials) / math.comb(n, trials)
        else:
            pass_at_k = 1.0 if c > 0 else 0.0
        pass_pow_k = (pass_at_1 ** trials) if n else 0.0
        tasks_summary[task_id] = {
            "passed_count": c,
            "total_trials": n,
            "pass_at_1": pass_at_1,
            "pass_at_k": pass_at_k,
            "pass_pow_k": pass_pow_k,
        }

    total_tool_calls = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_duration_ms = 0
    total_cost_usd = 0.0
    has_cost = False
    tps_samples: list[float] = []
    for item in results:
        receipt = item.get("receipt")
        if isinstance(receipt, dict):
            total_tool_calls += int(receipt.get("tool_calls") or 0)
            total_prompt_tokens += int(receipt.get("prompt_tokens") or 0)
            total_completion_tokens += int(receipt.get("completion_tokens") or 0)
            total_duration_ms += int(receipt.get("duration_ms") or 0)
            cost = receipt.get("estimated_cost_usd")
            if isinstance(cost, (int, float)) and math.isfinite(cost):
                total_cost_usd += float(cost)
                has_cost = True
            tps = receipt.get("tokens_per_sec")
            if isinstance(tps, (int, float)) and math.isfinite(tps) and tps > 0:
                tps_samples.append(float(tps))

    total_runs = len(results)
    passed_runs = sum(1 for item in results if item.get("passed"))
    num_tasks = len(tasks_summary)
    out: dict[str, Any] = {
        "trials": trials,
        "tasks": tasks_summary,
        "total_runs": total_runs,
        "passed_runs": passed_runs,
        "pass_rate": (passed_runs / total_runs) if total_runs else 0.0,
        "mean_pass_at_1": (sum(t["pass_at_1"] for t in tasks_summary.values()) / num_tasks) if num_tasks else 0.0,
        "mean_pass_at_k": (sum(t["pass_at_k"] for t in tasks_summary.values()) / num_tasks) if num_tasks else 0.0,
        "mean_pass_pow_k": (sum(t["pass_pow_k"] for t in tasks_summary.values()) / num_tasks) if num_tasks else 0.0,
        "total_tool_calls": total_tool_calls,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_duration_ms": total_duration_ms,
    }
    if has_cost:
        out["total_estimated_cost_usd"] = round(total_cost_usd, 6)
    if tps_samples:
        out["mean_tokens_per_sec"] = round(sum(tps_samples) / len(tps_samples), 1)
    return out


def format_summary_table(summary: dict[str, Any]) -> str:
    """Format an aggregate eval summary as a compact plain-text table."""
    trials = int(summary["trials"])
    tasks = summary["tasks"]
    total_runs = int(summary["total_runs"])
    passed_runs = int(summary["passed_runs"])
    total_ratio = f"{passed_runs}/{total_runs}"
    task_width = max([len("Task"), len("Total"), *(len(task_id) for task_id in tasks)], default=4)
    passed_width = max(
        [len("Passed"), len(total_ratio),
         *(len(f"{stats['passed_count']}/{stats['total_trials']}") for stats in tasks.values())],
        default=6,
    )
    show_k = trials > 1
    k_header = f"pass@{trials}"
    pow_header = f"pass^{trials}"
    k_width = max(7, len(k_header))
    pow_width = max(7, len(pow_header))

    lines = [f"Eval summary (k={trials}):"]
    if show_k:
        lines.append(
            f"{'Task':<{task_width}}  {'Passed':>{passed_width}}  {'pass@1':>7}  "
            f"{k_header:>{k_width}}  {pow_header:>{pow_width}}"
        )
        rule = f"{'-' * task_width}  {'-' * passed_width}  {'-' * 7}  {'-' * k_width}  {'-' * pow_width}"
    else:
        lines.append(f"{'Task':<{task_width}}  {'Passed':>{passed_width}}  {'pass@1':>7}")
        rule = f"{'-' * task_width}  {'-' * passed_width}  {'-' * 7}"
    lines.append(rule)
    for task_id, stats in tasks.items():
        ratio = f"{stats['passed_count']}/{stats['total_trials']}"
        if show_k:
            lines.append(
                f"{task_id:<{task_width}}  {ratio:>{passed_width}}  "
                f"{stats['pass_at_1']:>7.2f}  {stats['pass_at_k']:>{k_width}.2f}  "
                f"{stats['pass_pow_k']:>{pow_width}.2f}"
            )
        else:
            lines.append(f"{task_id:<{task_width}}  {ratio:>{passed_width}}  {stats['pass_at_1']:>7.2f}")
    lines.append(rule)
    if show_k:
        lines.append(
            f"{'Total':<{task_width}}  {total_ratio:>{passed_width}}  "
            f"{summary['mean_pass_at_1']:>7.2f}  {summary['mean_pass_at_k']:>{k_width}.2f}  "
            f"{summary['mean_pass_pow_k']:>{pow_width}.2f}"
        )
    else:
        lines.append(f"{'Total':<{task_width}}  {total_ratio:>{passed_width}}  {summary['mean_pass_at_1']:>7.2f}")
    footer = (
        f"Pass rate: {summary['pass_rate'] * 100:.1f}% ({total_ratio}) | "
        f"tool calls: {summary['total_tool_calls']} | "
        f"tokens: {summary['total_prompt_tokens']} in / {summary['total_completion_tokens']} out | "
        f"duration: {summary['total_duration_ms']} ms"
    )
    if summary.get("mean_tokens_per_sec") is not None:
        footer += f" | {summary['mean_tokens_per_sec']:.1f} tok/s"
    if summary.get("total_estimated_cost_usd") is not None:
        footer += f" | ~${summary['total_estimated_cost_usd']:.4f}"
    lines.append(footer)
    return "\n".join(lines)


def cargo_target_directory(repo_root: Path) -> Path | None:
    """Where Cargo builds this checkout, or None if Cargo can't say.

    Not always ./target: Cargo config and CARGO_TARGET_DIR can both move it.
    """
    try:
        done = subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1"],
                              cwd=repo_root, capture_output=True, text=True, check=True)
        return Path(json.loads(done.stdout)["target_directory"])
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError):
        return None


def release_binary(repo_root: Path) -> Path | None:
    """This checkout's release binary. A binary left behind in ./target would be
    evaluated instead if this assumed the default location."""
    target = cargo_target_directory(repo_root)
    return target / "release/cricket" if target else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--tasks-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--transcripts-dir", type=Path)
    parser.add_argument("--agent", default=os.environ.get("CRICKET_EVAL_AGENT"),
                        help="explicit agent executable; otherwise build this checkout")
    parser.add_argument("--no-build", action="store_true",
                        help="use the last release build or PATH cricket without rebuilding")
    parser.add_argument("--jobs", type=int, default=1,
                        help="number of concurrent task/trial executions (default: 1)")
    parser.add_argument("--trials", type=int, default=1,
                        help="number of trials to run per task (default: 1)")
    parser.add_argument("--provider", help="forward --provider <PROVIDER> to cricket")
    parser.add_argument("--model", help="forward --model <MODEL> to cricket")
    parser.add_argument("--api-url", help="forward --api-url <URL> to cricket")
    parser.add_argument("--num-ctx", type=int, help="forward --num-ctx <TOKENS> to cricket")
    parser.add_argument("--timeout-scale", type=float, default=1,
                        help="multiply every task's time limit, for models on slow local hardware")
    parser.add_argument("--judge", choices=("off", "shadow", "on"),
                        help="forward --judge <MODE> to cricket (e.g. shadow for Jev baselines)")
    parser.add_argument("--agent-arg", action="append", default=[],
                        help="extra argument forwarded to cricket before -c (repeatable; use --agent-arg=--flag for dashed flags)")
    parser.add_argument("--task", action="append", default=[],
                        help="only run tasks whose filename/id matches this substring (repeatable)")
    parser.add_argument("extra_agent_args", nargs="*",
                        help="optional extra cricket flags passed after '--'")
    args = parser.parse_args()

    if not args.timeout_scale > 0:
        parser.error("--timeout-scale must be above 0")
    if args.jobs < 1:
        print(f"eval: --jobs must be >= 1 (got {args.jobs})", file=sys.stderr)
        return 2
    if args.trials < 1:
        print(f"eval: --trials must be >= 1 (got {args.trials})", file=sys.stderr)
        return 2

    global_agent_args: list[str] = []
    if args.provider:
        global_agent_args.extend(["--provider", args.provider])
    if args.model:
        global_agent_args.extend(["--model", args.model])
    if args.api_url:
        global_agent_args.extend(["--api-url", args.api_url])
    if args.num_ctx is not None:
        global_agent_args.extend(["--num-ctx", str(args.num_ctx)])
    if args.judge:
        global_agent_args.extend(["--judge", args.judge])
    global_agent_args.extend(args.agent_arg)
    global_agent_args.extend(args.extra_agent_args)

    repo_root = args.repo_root.resolve()
    tasks_dir = (args.tasks_dir or repo_root / "evals/tasks").resolve()
    results_dir = (args.results_dir or repo_root / "evals/results").resolve()
    transcripts_dir = (args.transcripts_dir or repo_root / "evals/transcripts").resolve()
    agent = args.agent
    if not agent and args.no_build:
        candidate = release_binary(repo_root)
        agent = str(candidate) if candidate and candidate.is_file() else shutil.which("cricket")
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
        build = subprocess.run(["cargo", "build", "--release", "-j", str(MAX_CARGO_JOBS)], cwd=repo_root)
        if build.returncode:
            return build.returncode
        built = release_binary(repo_root)
        if built is None or not built.is_file():
            print("eval: cargo built no release binary where it said it would", file=sys.stderr)
            return 2
        agent = str(built)
        print(f"eval: using {agent}", file=sys.stderr)
    elif not Path(agent).is_file() and shutil.which(agent) is None:
        print(f"eval: agent executable unavailable: {agent}", file=sys.stderr)
        return 2

    task_files = sorted(tasks_dir.glob("*.json"))
    if args.task:
        needles = [n.lower() for n in args.task]
        task_files = [
            tf for tf in task_files
            if any(needle in tf.stem.lower() for needle in needles)
        ]
    if not task_files:
        print(f"eval: no task JSON files matched in {tasks_dir}", file=sys.stderr)
        return 2
    try:
        own_projects = {tf for tf in task_files if json.loads(tf.read_text(encoding="utf-8")).get("project")}
        build_folders = BuildFolders(repo_root, args.jobs, needs_seed=len(own_projects) < len(task_files))
    except RuntimeError as exc:
        print(f"eval: {exc}", file=sys.stderr)
        return 2
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_transcripts_dir = transcripts_dir / stamp
    run_transcripts_dir.mkdir(parents=True, exist_ok=True)
    result_file = results_dir / f"results_{stamp}.json"
    work_items: list[tuple[Path, int | None]] = [
        (task_file, trial if args.trials > 1 else None)
        for task_file in task_files
        for trial in range(1, args.trials + 1)
    ]

    def execute_item(task_file: Path, trial: int | None) -> dict[str, Any]:
        try:
            with build_folders.workspace(own_project=task_file in own_projects) as cargo_env:
                return run_task(task_file, repo_root, agent, run_transcripts_dir, trial=trial,
                                global_agent_args=global_agent_args, cargo_env=cargo_env,
                                timeout_scale=args.timeout_scale)
        except Exception as exc:  # preserve a machine-readable failure record
            record: dict[str, Any] = {
                "task": task_file.stem, "passed": False, "details": f"runner error: {exc}",
            }
            if trial is not None:
                record["trial"] = trial
            return record

    if args.jobs == 1:
        results: list[dict[str, Any]] = []
        for task_file, trial in work_items:
            label = f"{task_file.stem} (trial {trial}/{args.trials})" if trial is not None else task_file.stem
            print(f"Running task: {label}", flush=True)
            result = execute_item(task_file, trial)
            results.append(result)
            print(f"  {'PASS' if result['passed'] else 'FAIL'}", flush=True)
    else:
        ordered_results: list[dict[str, Any] | None] = [None] * len(work_items)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as executor:
            future_to_index: dict[concurrent.futures.Future[dict[str, Any]], tuple[int, str]] = {}
            for index, (task_file, trial) in enumerate(work_items):
                label = f"{task_file.stem} (trial {trial}/{args.trials})" if trial is not None else task_file.stem
                print(f"Running task: {label}", flush=True)
                future = executor.submit(execute_item, task_file, trial)
                future_to_index[future] = (index, label)
            for future in concurrent.futures.as_completed(future_to_index):
                index, label = future_to_index[future]
                result = future.result()
                ordered_results[index] = result
                print(f"  {'PASS' if result['passed'] else 'FAIL'} {label}", flush=True)
        results = [item for item in ordered_results if item is not None]

    result_file.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = compute_summary(results, args.trials)
    summary_file = results_dir / f"summary_{stamp}.json"
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Results: {result_file}")
    print(f"Summary: {summary_file}", file=sys.stderr)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(format_summary_table(summary), file=sys.stderr)
    return 0 if all(item.get("passed") for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
