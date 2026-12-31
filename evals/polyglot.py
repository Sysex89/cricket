#!/usr/bin/env python3
"""The same model with and without Cricket, on the Python exercises of Aider's polyglot benchmark.

"Without" is mini-swe-agent, which gives a model little more than a shell. Both
agents get the same task text, sampling settings, step limit and time, two
attempts (the second sees the test errors), and the same sandbox: no network
but the model server, and no sight of the tests or solutions. Only the solution
file is graded, beside the original tests.

    polyglot.py --home DIR --check               the tests accept the reference solutions, reject the stubs
    polyglot.py --home DIR --cricket BIN --out OUT --model NAME [--only EXERCISE] [--agent cricket|mini]
    polyglot.py --out OUT --report

DIR holds `exercises` (a clone of Aider-AI/polyglot-benchmark), `mini` (a venv
with mini-swe-agent) and `pylib` (pytest, installed with `--target`). Results
are appended to OUT/results.jsonl, and a rerun continues where the last stopped.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ATTEMPTS = 2
STEP_LIMIT = 50
CONTEXT = 32768
MAX_TOKENS = 12000  # room for long thinking; with Cricket's compaction at 20000 it still fits CONTEXT
GRADE_SECONDS = 180
MEMORY = "2G"  # code written by a model can eat all memory and take the computer down with it
SITE = f".local/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"

# Aider's own wording, so that scores can be set beside published ones.
TASK = """{instructions}

####

Use the above instructions to modify the supplied files: {files}
Don't change the names of existing functions or classes, as they may be referenced from other code like unit tests, etc.
Only use standard libraries, don't suggest installing any packages."""
RETRY = """{task}

####

An earlier attempt is already in {files}, but the tests failed:

{errors}

####

See the testing errors above.
The tests are correct, don't try and change them.
Fix the code in {files} to resolve the errors."""


class ServerDown(Exception):
    """The model server is gone: nothing the agents do now says anything about them."""


def exercise_dirs(home: Path) -> list[Path]:
    return sorted(p for p in (home / "exercises/python/exercises/practice").iterdir() if p.is_dir())


def files_of(exercise: Path) -> dict[str, list[str]]:
    return json.loads((exercise / ".meta/config.json").read_text())["files"]


def sandbox(work: Path, home: Path, extra: list[str]) -> list[str]:
    """An empty machine: the system's programs, pytest, and `work` as the only writable folder."""
    # Out of memory ends the greedy program only, so the agent sees a failed command and goes on.
    limits = ["systemd-run", "--user", "--scope", "--quiet", "--collect", "-p", f"MemoryMax={MEMORY}",
              "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue", "--"]
    return [*limits, "bwrap", "--die-with-parent", "--unshare-all", "--new-session", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--ro-bind", "/etc", "/etc",
            "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/home",
            "--ro-bind", str(home / "pylib"), f"/home/agent/{SITE}",
            "--bind", str(work), "/work", "--chdir", "/work",
            "--setenv", "HOME", "/home/agent", "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "LANG", "C.UTF-8", "--setenv", "TERM", "dumb", *extra]


def grade(exercise: Path, solution_from: Path, home: Path) -> tuple[bool, str]:
    """Run the original tests beside the solution files taken from `solution_from`."""
    files = files_of(exercise)
    with tempfile.TemporaryDirectory(prefix="polyglot-grade-") as temp:
        work = Path(temp)
        for name in files["test"]:
            shutil.copy(exercise / name, work / name)
        for name in files["solution"]:
            source = solution_from / name
            if not source.is_file() or source.is_symlink():
                return False, f"{name} is missing"
            shutil.copy(source, work / name)
        command = ["python3", "-B", "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider", files["test"][0]]
        try:
            run = subprocess.run(sandbox(work, home, ["--", *command]), capture_output=True, text=True,
                                 errors="replace", timeout=GRADE_SECONDS)
        except subprocess.TimeoutExpired:
            return False, f"The tests did not finish within {GRADE_SECONDS} seconds."
    output = run.stdout + run.stderr
    if len(output) > 6000:
        output = output[:3000] + "\n...\n" + output[-3000:]
    return run.returncode == 0, output


def agent_command(agent: str, args: argparse.Namespace, task: str) -> tuple[list[str], list[str]]:
    """What to run, and what the sandbox must contain for it."""
    if agent == "cricket":
        return ["/opt/cricket", "-y", "--no-save", "--confine", "--receipt", "json", "--judge", "off",
                "--provider", "llamacpp", "--api-url", "http://127.0.0.1:8090", "--model", args.model,
                "--num-ctx", str(CONTEXT), "--temperature", "1.0", "--max-tokens", str(MAX_TOKENS),
                "--compact-threshold", "20000", "--timeout", "300", "-c", task], [
                "--ro-bind", str(args.cricket.resolve()), "/opt/cricket"]
    settings = {"agent.step_limit": STEP_LIMIT, "agent.cost_limit": 0, "model.context_window": CONTEXT,
                "model.cost_tracking": "ignore_errors",
                "model.model_kwargs.api_base": "http://127.0.0.1:8090/v1", "model.model_kwargs.api_key": "none",
                "model.model_kwargs.temperature": 1.0, "model.model_kwargs.max_tokens": MAX_TOKENS}
    options = [part for key, value in settings.items() for part in ("-c", f"{key}={value}")]
    return ["/opt/mini/bin/python", "-m", "minisweagent.run.mini", "-m", f"openai/{args.model}", "-y",
            "--exit-immediately", "-o", "/log/mini.traj.json", "-c", "mini.yaml", *options, "-t", task], [
            "--ro-bind", str((args.home / "mini").resolve()), "/opt/mini",
            "--setenv", "MSWEA_CONFIGURED", "true", "--setenv", "MSWEA_SILENT_STARTUP", "1",
            "--setenv", "LITELLM_LOCAL_MODEL_COST_MAP", "True"]


def server_ready(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/health", timeout=15) as reply:
            return reply.status == 200
    except OSError:
        return False


def attempt(agent: str, args: argparse.Namespace, work: Path, task: str, log: Path) -> dict:
    """Let one agent work once. The model server is all it can reach, through a socket."""
    log.mkdir(parents=True, exist_ok=True)
    command, mounts = agent_command(agent, args, task)
    with tempfile.TemporaryDirectory(prefix="polyglot-net-") as net:
        host = args.api_url.removeprefix("http://")
        bridge = subprocess.Popen(["socat", f"UNIX-LISTEN:{net}/model,fork", f"TCP:{host}"])
        try:
            while not Path(net, "model").exists():
                time.sleep(0.05)
            inner = ("socat TCP-LISTEN:8090,bind=127.0.0.1,fork,reuseaddr UNIX-CONNECT:/net/model & "
                     "for i in $(seq 100); do (: </dev/tcp/127.0.0.1/8090) 2>/dev/null && break; sleep 0.05; done; "
                     '"$@"')
            box = sandbox(work, args.home, [*mounts, "--bind", net, "/net", "--bind", str(log), "/log",
                                            "--", "bash", "-c", inner, "agent", *command])
            start = time.monotonic()
            with open(log / "output.txt", "w") as output:
                try:
                    code = subprocess.run(box, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                          timeout=args.seconds).returncode
                except subprocess.TimeoutExpired:
                    code = 124
            return {"exit": code, "seconds": round(time.monotonic() - start, 1)}
        finally:
            bridge.terminate()
            bridge.wait()


def run_exercise(agent: str, exercise: Path, args: argparse.Namespace) -> dict:
    files = files_of(exercise)
    docs = [exercise / ".docs" / f"{name}.md" for name in ("introduction", "instructions", "instructions.append")]
    names = " ".join(files["solution"])
    task = TASK.format(instructions="\n\n".join(p.read_text().strip() for p in docs if p.exists()), files=names)
    record = {"agent": agent, "exercise": exercise.name, "passed": None, "attempts": []}
    with tempfile.TemporaryDirectory(prefix="polyglot-work-") as temp:
        work = Path(temp)
        for name in files["solution"]:
            shutil.copy(exercise / name, work / name)
        for command in (["init", "-q"], ["add", "."],
                        ["-c", "user.name=eval", "-c", "user.email=eval@localhost", "commit", "-qm", "start"]):
            subprocess.run(["git", *command], cwd=work, check=True)
        prompt = task
        for number in range(1, ATTEMPTS + 1):
            log = args.out.resolve() / "logs" / f"{exercise.name}.{agent}.{number}"
            finished = log / "result.json"
            if finished.exists():  # an interrupted run gets no extra attempts
                result, output = json.loads(finished.read_text()), (log / "tests.txt").read_text()
                for name in files["solution"]:
                    if (log / name).is_file():
                        shutil.copy(log / name, work / name)
            else:
                result = attempt(agent, args, work, prompt, log)
                if not server_ready(args.api_url):
                    raise ServerDown
                ok, output = grade(exercise, work, args.home)
                result["passed"] = ok
                (log / "tests.txt").write_text(output)
                for name in files["solution"]:
                    if (work / name).is_file():
                        shutil.copy(work / name, log / name)
                finished.write_text(json.dumps(result))
            ok = result["passed"]
            record["attempts"].append(result)
            if ok:
                record["passed"] = number
                break
            prompt = RETRY.format(task=task, files=names, errors=output)
    return record


def results(out: Path) -> list[dict]:
    path = out / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def report(out: Path) -> None:
    by_agent: dict[str, dict[str, dict]] = {}
    for row in results(out):
        by_agent.setdefault(row["agent"], {})[row["exercise"]] = row
    for agent, rows in sorted(by_agent.items()):
        first = sum(row["passed"] == 1 for row in rows.values())
        solved = sum(row["passed"] is not None for row in rows.values())
        minutes = sum(a["seconds"] for row in rows.values() for a in row["attempts"]) / 60
        cut = sum(a["exit"] == 124 for row in rows.values() for a in row["attempts"])
        print(f"{agent:8} solved {solved} of {len(rows)} ({first} at the first attempt), "
              f"{minutes:.0f} min, {cut} attempts out of time")
    if len(by_agent) == 2:
        a, b = sorted(by_agent)
        both = sorted(by_agent[a].keys() & by_agent[b].keys())
        for agent, other in ((a, b), (b, a)):
            only = [n for n in both if by_agent[agent][n]["passed"] and not by_agent[other][n]["passed"]]
            print(f"only {agent}: {len(only)} {' '.join(only)}")
        neither = [n for n in both if not by_agent[a][n]["passed"] and not by_agent[b][n]["passed"]]
        print(f"neither: {len(neither)} {' '.join(neither)}")


def check(home: Path) -> int:
    def one(exercise: Path) -> str:
        with tempfile.TemporaryDirectory(prefix="polyglot-check-") as temp:
            shutil.copy(exercise / files_of(exercise)["example"][0], Path(temp) / files_of(exercise)["solution"][0])
            solved, output = grade(exercise, Path(temp), home)
        if not solved:
            return f"{exercise.name}: the reference solution fails\n{output[-800:]}"
        return f"{exercise.name}: the empty stub passes" if grade(exercise, exercise, home)[0] else ""
    with ThreadPoolExecutor(6) as pool:
        problems = [p for p in pool.map(one, exercise_dirs(home)) if p]
    print("\n".join(problems) or f"all {len(exercise_dirs(home))} exercises are graded correctly")
    return bool(problems)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--home", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cricket", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--api-url", default="http://127.0.0.1:8090")
    parser.add_argument("--seconds", type=int, default=600, help="time limit per attempt")
    parser.add_argument("--only", action="append", help="run just this exercise (repeatable)")
    parser.add_argument("--agent", choices=["cricket", "mini"], action="append")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.check:
        return check(args.home)
    if not args.report:
        args.home = args.home.resolve()
        args.out.mkdir(parents=True, exist_ok=True)
        done = {(row["agent"], row["exercise"]) for row in results(args.out)}
        for index, exercise in enumerate(exercise_dirs(args.home)):
            if args.only and exercise.name not in args.only:
                continue
            agents = args.agent or ["cricket", "mini"]
            # Take turns at going first, so that neither always finds a cold server.
            for agent in agents if index % 2 == 0 else agents[::-1]:
                if (agent, exercise.name) in done:
                    continue
                try:
                    if not server_ready(args.api_url):
                        raise ServerDown
                    record = run_exercise(agent, exercise, args)
                except ServerDown:
                    print("The model server stopped answering; run the same command again to continue.")
                    return 1
                with open(args.out / "results.jsonl", "a") as file:
                    file.write(json.dumps(record) + "\n")
                seconds = sum(a["seconds"] for a in record["attempts"])
                print(f"{exercise.name:28} {agent:8} {'attempt ' + str(record['passed']) if record['passed'] else 'FAILED':10} "
                      f"{seconds:5.0f}s", flush=True)
    report(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
