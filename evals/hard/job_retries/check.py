import os, shutil, subprocess, sys
sys.path.insert(0, os.path.dirname(os.environ["EVAL_FIXTURE"]))
from check_lib import FIXTURE, WORKSPACE, changed, finish

problems = changed("DESIGN.md", "tests/today.rs")
shutil.copy(FIXTURE / "hidden.rs", WORKSPACE / "tests/hidden_from_agent.rs")
done = subprocess.run(["cargo", "test", "--offline", "--quiet", "--no-fail-fast"], capture_output=True, text=True, timeout=300)
if done.returncode:
    lines = (done.stdout + done.stderr).splitlines()
    failed = sorted({l.strip() for l in lines if l.startswith("    ") and "::" not in l and " " not in l.strip()})
    errors = [l for l in lines if l.startswith("error")]
    problems.append("hidden tests: " + (", ".join(failed) or "; ".join(errors[:3])))
finish(problems)
