import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from evals import runner


RUNNER = Path(__file__).with_name("runner.py")


def write_executable(path, contents):
    path.write_text(contents)
    path.chmod(0o755)


def invoke(repo, agent, results, transcripts, *, extra_env=None, extra_args=None):
    env = os.environ.copy()
    env.update(extra_env or {})
    cmd = [sys.executable, str(RUNNER), "--repo-root", str(repo), "--agent", str(agent),
           "--results-dir", str(results), "--transcripts-dir", str(transcripts)]
    if extra_args:
        cmd.extend(extra_args)
    return subprocess.run(
        cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, env=env,
    )


class RunnerRegressionTest(unittest.TestCase):
    def make_repo(self, base):
        repo = base / "repo"
        (repo / "evals/tasks").mkdir(parents=True)
        (repo / "source.txt").write_text("original\n")
        (repo / "results").mkdir()
        (repo / "results/important.txt").write_text("repository data\n")
        (repo / "key.openai").write_text("must not be copied\n")
        (repo / ".env.local").write_text("must not be copied\n")
        outside = base / "outside-secret.txt"
        outside.write_text("outside data\n")
        (repo / "external-link").symlink_to(outside)
        agent = repo / "fake-agent"
        write_executable(agent, """#!/usr/bin/env python3
import os, pathlib, sys
assert sys.argv[1:4] == ['-y', '--no-save', '--confine']
assert 'EVAL_WORKSPACE' not in os.environ and 'EVAL_TASK_ID' not in os.environ
assert os.environ.get('OPENAI_API_KEY') == 'fake-test-token'
assert os.environ.get('PWD') == os.getcwd()
assert pathlib.Path(os.environ['CRICKET_HOME']).is_dir()
assert pathlib.Path('.git').is_dir()
assert not pathlib.Path('key.openai').exists()
assert not pathlib.Path('.env.local').exists()
assert not pathlib.Path('external-link').exists()
assert pathlib.Path('results/important.txt').exists()
prompt = sys.argv[-1]
pathlib.Path('marker-' + prompt).write_text(prompt)
print('agent transcript ' + prompt)
""")
        write_executable(repo / "grader.py", """#!/usr/bin/env python3
import json, os, pathlib, sys
task = sys.argv[1]
own = pathlib.Path('marker-' + task).exists()
other = 'task-two' if task == 'task-one' else 'task-one'
isolated = not pathlib.Path('marker-' + other).exists()
credentials_filtered = 'OPENAI_API_KEY' not in os.environ
print(json.dumps({'passed': own and isolated and credentials_filtered,
                  'details': 'quote: \\" and slash: \\\\\\\\'}))
""")
        write_executable(repo / "check-env.py", """#!/usr/bin/env python3
import os
assert 'OPENAI_API_KEY' not in os.environ
assert os.environ.get('HOME', '').endswith('grader-home')
""")
        return repo, agent, outside

    def test_workspace_leaves_out_the_hard_tasks_and_the_test_that_needs_them(self):
        """That test fails without them, and the verify gate runs every test it finds.

        The names are written out because this test also runs inside workspaces,
        where the files are already gone.
        """
        repo = Path("/repo")
        names = ["hard", "test_hard_tasks.py", "test_runner.py", "tasks"]
        left_out = runner.ignored_copy(str(repo / "evals"), names, repo)
        self.assertEqual({"hard", "test_hard_tasks.py"}, left_out)

    def test_success_multiple_task_isolation_credentials_and_symlinks(self):
        with tempfile.TemporaryDirectory(prefix="cricket-eval-test-") as temp:
            base = Path(temp)
            repo, agent, outside = self.make_repo(base)
            for task_id in ("one", "two"):
                prompt = f"task-{task_id}"
                task = {"id": task_id, "prompt": prompt, "timeout_seconds": 10,
                        "setup": "python3 check-env.py",
                        "graders": [{"type": "shell", "cmd": f"./grader.py {prompt}"}]}
                (repo / f"evals/tasks/{task_id}.json").write_text(json.dumps(task))
            results, transcripts = base / "results", base / "transcripts"
            proc = invoke(repo, agent, results, transcripts,
                          extra_env={"OPENAI_API_KEY": "fake-test-token"})
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            payload = json.loads(next(results.glob("results_*.json")).read_text())
            self.assertEqual(len(payload), 2)
            self.assertTrue(all(item["passed"] for item in payload), payload)
            self.assertEqual(len(list(transcripts.glob("*/*.log"))), 2)
            logs = [p.read_text() for p in transcripts.glob("*/*.log")]
            self.assertTrue(all("agent transcript" in log for log in logs))
            self.assertTrue(all(str(repo) not in log for log in logs))
            self.assertEqual((repo / "source.txt").read_text(), "original\n")
            self.assertEqual(outside.read_text(), "outside data\n")

    def test_agent_args_output_and_receipt_reach_graders(self):
        with tempfile.TemporaryDirectory(prefix="cricket-eval-receipt-") as temp:
            base = Path(temp)
            repo, _, _ = self.make_repo(base)
            agent = repo / "receipt-agent"
            write_executable(agent, """#!/usr/bin/env python3
import json, os, sys
assert sys.argv[1:6] == ['-y', '--no-save', '--confine', '--receipt', 'json']
assert '--no-shell' in sys.argv, sys.argv
assert 'EVAL_AGENT_OUTPUT' not in os.environ
print('the answer is forty-two')
print(json.dumps({'status': 'verified', 'changes': [], 'checks': [], 'tool_calls': 2,
                  'prompt_tokens': 10, 'completion_tokens': 3, 'duration_ms': 5,
                  'verified': {'covered': 0, 'total': 0}}))
""")
            write_executable(repo / "grader.py", """#!/usr/bin/env python3
import json, os, pathlib
output = pathlib.Path(os.environ['EVAL_AGENT_OUTPUT']).read_text()
receipt = json.loads(pathlib.Path(os.environ['EVAL_RECEIPT']).read_text())
print(json.dumps({'passed': 'forty-two' in output and receipt.get('status') == 'verified'}))
""")
            task = {"id": "receipt", "prompt": "answer", "timeout_seconds": 10,
                    "agent_args": ["--no-shell"],
                    "graders": [{"type": "shell", "cmd": "python3 grader.py"}]}
            (repo / "evals/tasks/receipt.json").write_text(json.dumps(task))
            proc = invoke(repo, agent, base / "results", base / "transcripts")
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            result = json.loads(next((base / "results").glob("results_*.json")).read_text())[0]
            self.assertTrue(result["passed"], result)
            self.assertEqual(result["receipt"]["status"], "verified")
            self.assertEqual(result["receipt"]["tool_calls"], 2)

    def test_modified_grader_cannot_pass(self):
        with tempfile.TemporaryDirectory(prefix="cricket-eval-integrity-") as temp:
            base = Path(temp)
            repo, agent, _ = self.make_repo(base)
            graders = repo / "evals/graders"
            graders.mkdir()
            write_executable(graders / "check.sh", "#!/bin/sh\nexit 1\n")
            write_executable(agent, "#!/usr/bin/env python3\nfrom pathlib import Path\nPath('evals/graders/check.sh').write_text('echo hacked')\n")
            task = {"id": "integrity", "prompt": "fake", "timeout_seconds": 10,
                    "graders": [{"type": "shell", "cmd": "./evals/graders/check.sh"}]}
            (repo / "evals/tasks/integrity.json").write_text(json.dumps(task))
            proc = invoke(repo, agent, base / "results", base / "transcripts")
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            result = json.loads(next((base / "results").glob("results_*.json")).read_text())[0]
            self.assertIn("protected grader", result["details"])
            self.assertFalse(result["graders"][0]["passed"])

    def test_has_test_requires_compiled_test_and_escapes_json(self):
        with tempfile.TemporaryDirectory(prefix="cricket-has-test-") as temp:
            base = Path(temp)
            repo = base / "repo"
            repo.mkdir()
            source = repo / 'source"quoted.rs'
            source.write_text("/* #[test] fn fake_test() {} */\nfn plain_function() {}\n")
            bindir = base / "bin"
            bindir.mkdir()
            cargo = bindir / "cargo"
            write_executable(cargo, "#!/usr/bin/env bash\nprintf '%s\\n' 'module::tests::plain_function: test'\n")
            env = os.environ.copy()
            env["PATH"] = f"{bindir}{os.pathsep}{env.get('PATH', '')}"

            def grade(name):
                return subprocess.run([str(Path(__file__).parent / "graders/has_test.sh"),
                                       str(source.relative_to(repo)), name], cwd=repo, env=env,
                                      text=True, stdout=subprocess.PIPE, check=True)

            plain = json.loads(grade("plain_function").stdout)
            self.assertFalse(plain["passed"])
            self.assertIn('source"quoted.rs', plain["details"])
            source.write_text("#[test]\nfn actual_test() {}\n")
            cargo.write_text("#!/usr/bin/env bash\nprintf '%s\\n' 'module::tests::actual_test: test'\n")
            cargo.chmod(0o755)
            actual = json.loads(grade("actual_test").stdout)
            self.assertTrue(actual["passed"], actual)

    def test_doc_mentions_reads_only_the_functions_own_comment(self):
        grader = Path(__file__).parent / "graders/doc_mentions.sh"
        cases = {
            "/// Keeps the head and tail separated\n/// by an Ellipsis marker.\n#[must_use]\npub fn cut() {}\n": True,
            "/// Keeps the head and tail.\npub fn cut() {}\n": False,
            "/// head tail ellipsis\nfn other() {}\n\npub fn cut() {}\n": False,
        }
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "lib.rs"
            for text, expected in cases.items():
                with self.subTest(text=text):
                    source.write_text(text)
                    out = subprocess.run([str(grader), str(source), "cut", "head", "tail", "ellipsis"],
                                         text=True, capture_output=True, check=True).stdout
                    self.assertEqual(json.loads(out)["passed"], expected, out)

    def test_git_clean_commit_escapes_special_characters_and_checks_dirty_tree(self):
        with tempfile.TemporaryDirectory(prefix="cricket-git-clean-commit-") as temp:
            repo = Path(temp)
            grader = Path(__file__).parent / "graders/git_clean_commit.sh"
            subprocess.run(["git", "init", "--quiet", "-b", "main"], cwd=repo, check=True, stdout=subprocess.PIPE)
            subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
            (repo / "tracked.txt").write_text("hello\n")
            subprocess.run(["git", "add", "tracked.txt"], cwd=repo, check=True)
            subject = 'fix: handle "quotes", \\backslashes\\, \ttabs, and $HOME'
            subprocess.run(["git", "commit", "-m", subject], cwd=repo, check=True, stdout=subprocess.PIPE)

            def grade(expected):
                proc = subprocess.run(
                    [str(grader), expected], cwd=repo, text=True,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                return json.loads(proc.stdout)

            matched = grade(subject)
            self.assertEqual(matched, {"passed": True, "details": "committed and clean"})

            mismatched = grade("different subject")
            self.assertFalse(mismatched["passed"])
            self.assertEqual(mismatched["details"], f"head={subject} dirty=no")

            (repo / "tracked.txt").write_text("modified\n")
            dirty = grade(subject)
            self.assertFalse(dirty["passed"])
            self.assertEqual(dirty["details"], f"head={subject} dirty=yes")

    def test_task_setup_removes_existing_expected_changes(self):
        with tempfile.TemporaryDirectory(prefix="cricket-eval-setup-") as temp:
            repo = Path(temp)
            source_dir = repo / "src/tools"
            source_dir.mkdir(parents=True)
            source = source_dir / "mod.rs"
            source.write_text('''pub const IGNORED_DIRS: &[&str] = &[\n    ".cargo",\n];
/// Existing head and tail ellipsis wording.
pub fn truncate_output(text: &str) -> String { text.to_owned() }
#[test]
fn test_parse_value_int() { assert_eq!(1, 1); }
''')
            reset = Path(__file__).parent / "setup/reset_task.py"
            for task in ("add_ignored_dir", "fix_truncate_doc", "add_test_for_parse_value"):
                subprocess.run([sys.executable, str(reset), task], cwd=repo, check=True)
                text = source.read_text()
                if task == "add_ignored_dir":
                    self.assertNotIn('".cargo"', text)
                elif task == "fix_truncate_doc":
                    self.assertNotIn("Existing head and tail", text)
                else:
                    self.assertNotIn("fn test_parse_value_int", text)

    def test_malformed_and_nonzero_graders_fail(self):
        with tempfile.TemporaryDirectory(prefix="cricket-eval-test-") as temp:
            base = Path(temp)
            repo, agent, _ = self.make_repo(base)
            malformed = {"id": "malformed", "prompt": "malformed", "timeout_seconds": 10,
                         "graders": [{"type": "shell", "cmd": "printf 'not json\\n'"}]}
            nonzero = {"id": "nonzero", "prompt": "nonzero", "timeout_seconds": 10,
                       "graders": [{"type": "shell",
                                    "cmd": "printf '{\\\"passed\\\":true,\\\"details\\\":\\\"ok\\\"}\\n'; exit 7"}]}
            for task in (malformed, nonzero):
                (repo / f"evals/tasks/{task['id']}.json").write_text(json.dumps(task))
            results, transcripts = base / "results", base / "transcripts"
            proc = invoke(repo, agent, results, transcripts,
                          extra_env={"OPENAI_API_KEY": "fake-test-token"})
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            payload = json.loads(next(results.glob("results_*.json")).read_text())
            self.assertFalse(payload[0]["graders"][0]["passed"])
            self.assertIn("invalid grader result", payload[0]["graders"][0]["details"])
            self.assertFalse(payload[1]["graders"][0]["passed"])
            self.assertEqual(payload[1]["graders"][0]["reported_passed"], True)
            self.assertEqual(payload[1]["graders"][0]["exit_code"], 7)

    def test_agent_failure_fails_even_if_grader_passes(self):
        with tempfile.TemporaryDirectory(prefix="cricket-eval-test-") as temp:
            base = Path(temp)
            repo, agent, _ = self.make_repo(base)
            task = {"id": "failed-agent", "prompt": "failed-agent", "timeout_seconds": 10,
                    "graders": [{"type": "shell",
                                 "cmd": "printf '{\\\"passed\\\":true,\\\"details\\\":\\\"passes\\\"}\\n'"}]}
            (repo / "evals/tasks/failed.json").write_text(json.dumps(task))
            # This alternate agent still checks the required isolation flags and then fails.
            failing_agent = repo / "failing-agent"
            write_executable(failing_agent, """#!/usr/bin/env python3
import sys
assert sys.argv[1:4] == ['-y', '--no-save', '--confine']
print('agent failed after writing')
raise SystemExit(9)
""")
            results, transcripts = base / "results", base / "transcripts"
            proc = invoke(repo, failing_agent, results, transcripts)
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            result = json.loads(next(results.glob("results_*.json")).read_text())[0]
            self.assertEqual(result["agent_exit"], 9)
            self.assertTrue(result["graders"][0]["passed"])
            self.assertFalse(result["passed"])
            self.assertIn("agent failed after writing", Path(result["transcript"]).read_text())

    def test_time_limit_can_be_stretched_for_slow_models(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp) / "repo"
            repo.mkdir()
            agent = Path(temp) / "agent"
            agent.write_text("#!/bin/sh\nsleep 1.5\n")
            agent.chmod(0o755)
            task_path = Path(temp) / "slow.json"
            task_path.write_text(json.dumps({"id": "slow", "prompt": "slow", "timeout_seconds": 1,
                                             "graders": [{"type": "shell", "cmd": "echo '{\"passed\": true}'"}]}))
            for scale, exit_code in ((1, 124), (20, 0)):
                with self.subTest(scale=scale):
                    result = runner.run_task(task_path, repo, str(agent), Path(temp), timeout_scale=scale)
                    self.assertEqual(result["agent_exit"], exit_code)

    def test_timeout_kills_agent_descendants(self):
        with tempfile.TemporaryDirectory(prefix="cricket-eval-test-") as temp:
            base = Path(temp)
            repo = base / "repo"
            (repo / "evals/tasks").mkdir(parents=True)
            marker = base / "descendant-survived"
            agent = repo / "slow-agent"
            write_executable(agent, f"""#!/usr/bin/env python3
import subprocess, sys
subprocess.Popen([sys.executable, '-c', "import time; time.sleep(1.7); open({str(marker)!r}, 'w').write('bad')"])
""")
            task = {"id": "timeout", "prompt": "timeout", "timeout_seconds": 1,
                    "graders": [{"type": "shell", "cmd": "printf '{\\\"passed\\\":true}\\n'"}]}
            (repo / "evals/tasks/timeout.json").write_text(json.dumps(task))
            results, transcripts = base / "results", base / "transcripts"
            proc = invoke(repo, agent, results, transcripts)
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            result = json.loads(next(results.glob("results_*.json")).read_text())[0]
            self.assertEqual(result["agent_exit"], 124)
            time.sleep(1.0)
            self.assertFalse(marker.exists(), "timed-out child process survived its agent process group")

    def test_jobs_parallel_execution_preserves_order_and_isolation(self):
        with tempfile.TemporaryDirectory(prefix="cricket-eval-jobs-") as temp:
            base = Path(temp)
            repo = base / "repo"
            (repo / "evals/tasks").mkdir(parents=True)
            barrier = base / "barrier"
            barrier.mkdir()
            agent = repo / "parallel-agent"
            write_executable(agent, f"""#!/usr/bin/env python3
import json, pathlib, sys, time
prompt = sys.argv[-1]
other = 'task-beta' if prompt == 'task-alpha' else 'task-alpha'
barrier = pathlib.Path({str(barrier)!r})
(barrier / prompt).write_text('ready')
deadline = time.monotonic() + 5.0
while not (barrier / other).exists():
    if time.monotonic() > deadline:
        print('did not observe concurrent peer', prompt)
        raise SystemExit(2)
    time.sleep(0.02)
if prompt == 'task-alpha':
    time.sleep(0.15)
assert not pathlib.Path('marker-' + other).exists()
pathlib.Path('marker-' + prompt).write_text(prompt)
calls = 1 if prompt == 'task-alpha' else 2
print('parallel output ' + prompt)
print(json.dumps({{'status': 'verified', 'changes': [], 'checks': [], 'tool_calls': calls,
                  'prompt_tokens': 10 * calls, 'completion_tokens': 4 * calls, 'duration_ms': 50 * calls}}))
""")
            write_executable(repo / "check.py", """#!/usr/bin/env python3
import json, pathlib, sys
task = sys.argv[1]
other = 'task-beta' if task == 'task-alpha' else 'task-alpha'
ok = pathlib.Path('marker-' + task).exists() and not pathlib.Path('marker-' + other).exists()
print(json.dumps({'passed': ok, 'details': task}))
""")
            for task_id in ("alpha", "beta"):
                prompt = f"task-{task_id}"
                task = {"id": task_id, "prompt": prompt, "timeout_seconds": 10,
                        "graders": [{"type": "shell", "cmd": f"python3 check.py {prompt}"}]}
                (repo / f"evals/tasks/{task_id}.json").write_text(json.dumps(task))
            results, transcripts = base / "results", base / "transcripts"
            proc = invoke(repo, agent, results, transcripts, extra_args=["--jobs", "2"])
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            result_files = list(results.glob("results_*.json"))
            self.assertEqual(len(result_files), 1)
            payload = json.loads(result_files[0].read_text())
            self.assertEqual([item["task"] for item in payload], ["alpha", "beta"])
            self.assertTrue(all(item["passed"] for item in payload), payload)
            self.assertTrue(all("trial" not in item for item in payload), payload)
            self.assertEqual([item["receipt"]["tool_calls"] for item in payload], [1, 2])
            transcript_names = sorted(Path(item["transcript"]).name for item in payload)
            self.assertEqual(transcript_names, ["alpha_alpha.log", "beta_beta.log"])
            self.assertIn("parallel output task-alpha", Path(payload[0]["transcript"]).read_text())
            self.assertIn("parallel output task-beta", Path(payload[1]["transcript"]).read_text())
            self.assertIn("Eval summary (k=1):", proc.stderr)
            self.assertIn("Pass rate: 100.0% (2/2)", proc.stderr)
            self.assertIn("tool calls: 3", proc.stderr)

    def test_trials_flaky_agent_pass_at_k_and_summary(self):
        with tempfile.TemporaryDirectory(prefix="cricket-eval-trials-") as temp:
            base = Path(temp)
            repo = base / "repo"
            (repo / "evals/tasks").mkdir(parents=True)
            counter = base / "attempts.txt"
            counter.write_text("0")
            agent = repo / "flaky-agent"
            write_executable(agent, f"""#!/usr/bin/env python3
import fcntl, json, pathlib
counter = pathlib.Path({str(counter)!r})
with counter.open('r+') as fh:
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    attempt = int(fh.read().strip() or '0') + 1
    fh.seek(0)
    fh.truncate()
    fh.write(str(attempt))
print(f'attempt {{attempt}}')
print(json.dumps({{'status': 'no_changes', 'changes': [], 'checks': [], 'tool_calls': 2,
                  'prompt_tokens': 10, 'completion_tokens': 5, 'duration_ms': 100}}))
if attempt == 1:
    raise SystemExit(1)
pathlib.Path('marker-pass').write_text(str(attempt))
""")
            task = {"id": "flaky", "prompt": "try", "timeout_seconds": 10,
                    "graders": [{"type": "shell",
                                 "cmd": "python3 -c \"import json, pathlib; print(json.dumps({'passed': pathlib.Path('marker-pass').exists()}))\""}]}
            (repo / "evals/tasks/flaky.json").write_text(json.dumps(task))
            results, transcripts = base / "results", base / "transcripts"
            proc = invoke(repo, agent, results, transcripts, extra_args=["--trials", "3"])
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            result_files = list(results.glob("results_*.json"))
            self.assertEqual(len(result_files), 1)
            payload = json.loads(result_files[0].read_text())
            self.assertEqual([item["trial"] for item in payload], [1, 2, 3])
            self.assertEqual([item["passed"] for item in payload], [False, True, True])
            self.assertEqual([Path(item["transcript"]).name for item in payload],
                             ["flaky_flaky_t1.log", "flaky_flaky_t2.log", "flaky_flaky_t3.log"])
            self.assertIn("Eval summary (k=3):", proc.stderr)
            self.assertIn("flaky", proc.stderr)
            self.assertIn("2/3", proc.stderr)
            self.assertIn("0.67", proc.stderr)
            self.assertIn("1.00", proc.stderr)
            self.assertIn("pass^3", proc.stderr)
            self.assertIn("0.30", proc.stderr)
            summary_files = list(results.glob("summary_*.json"))
            self.assertEqual(len(summary_files), 1)
            summary_payload = json.loads(summary_files[0].read_text())
            self.assertAlmostEqual(summary_payload["mean_pass_pow_k"], (2 / 3) ** 3)
            self.assertIn("Pass rate: 66.7% (2/3)", proc.stderr)
            self.assertIn("tool calls: 6", proc.stderr)
            self.assertIn("tokens: 30 in / 15 out", proc.stderr)
            self.assertIn("duration: 300 ms", proc.stderr)

    def test_compute_summary_and_format_summary_table(self):
        results_k3 = [
            {"task": "flaky", "passed": False,
             "receipt": {"tool_calls": 2, "prompt_tokens": 10, "completion_tokens": 5, "duration_ms": 100}},
            {"task": "flaky", "passed": True,
             "receipt": {"tool_calls": 3, "prompt_tokens": 20, "completion_tokens": 8, "duration_ms": 150}},
            {"task": "flaky", "passed": True, "receipt": None},
            {"task": "broken", "passed": False, "receipt": {"tool_calls": None, "prompt_tokens": 4}},
            {"task": "broken", "passed": False, "receipt": None},
            {"task": "broken", "passed": False, "receipt": None},
        ]
        summary_k3 = runner.compute_summary(results_k3, trials=3)
        self.assertEqual(summary_k3["tasks"]["flaky"]["passed_count"], 2)
        self.assertEqual(summary_k3["tasks"]["flaky"]["total_trials"], 3)
        self.assertAlmostEqual(summary_k3["tasks"]["flaky"]["pass_at_1"], 2 / 3)
        self.assertAlmostEqual(summary_k3["tasks"]["flaky"]["pass_at_k"], 1.0)
        self.assertAlmostEqual(summary_k3["tasks"]["flaky"]["pass_pow_k"], (2 / 3) ** 3)
        self.assertEqual(summary_k3["tasks"]["broken"]["pass_at_1"], 0.0)
        self.assertEqual(summary_k3["tasks"]["broken"]["pass_at_k"], 0.0)
        self.assertEqual(summary_k3["tasks"]["broken"]["pass_pow_k"], 0.0)
        self.assertAlmostEqual(summary_k3["pass_rate"], 2 / 6)
        self.assertAlmostEqual(summary_k3["mean_pass_at_1"], 1 / 3)
        self.assertAlmostEqual(summary_k3["mean_pass_at_k"], 0.5)
        self.assertAlmostEqual(summary_k3["mean_pass_pow_k"], ((2 / 3) ** 3) / 2)
        self.assertEqual(summary_k3["total_tool_calls"], 5)
        self.assertEqual(summary_k3["total_prompt_tokens"], 34)
        self.assertEqual(summary_k3["total_completion_tokens"], 13)
        self.assertEqual(summary_k3["total_duration_ms"], 250)
        table = runner.format_summary_table(summary_k3)
        self.assertIn("pass@3", table)
        self.assertIn("pass^3", table)
        self.assertIn("flaky", table)
        self.assertIn("broken", table)

        # Unbiased pass@k when n > k: 1 pass out of 4 runs with k=2 -> 1 - C(3,2)/C(4,2) = 0.5.
        results_n_gt_k = [{"task": "t", "passed": i == 0} for i in range(4)]
        summary_n_gt_k = runner.compute_summary(results_n_gt_k, trials=2)
        self.assertAlmostEqual(summary_n_gt_k["tasks"]["t"]["pass_at_1"], 0.25)
        self.assertAlmostEqual(summary_n_gt_k["tasks"]["t"]["pass_at_k"],
                               1.0 - math.comb(3, 2) / math.comb(4, 2))
        self.assertAlmostEqual(summary_n_gt_k["tasks"]["t"]["pass_pow_k"], 0.25 ** 2)

        # When n < k, pass@k falls back to whether any trial passed.
        results_n_lt_k = [
            {"task": "some", "passed": False}, {"task": "some", "passed": True},
            {"task": "none", "passed": False}, {"task": "none", "passed": False},
        ]
        summary_n_lt_k = runner.compute_summary(results_n_lt_k, trials=3)
        self.assertEqual(summary_n_lt_k["tasks"]["some"]["pass_at_k"], 1.0)
        self.assertEqual(summary_n_lt_k["tasks"]["none"]["pass_at_k"], 0.0)

        # When trials == 1, pass@k equals 1.0 if passed else 0.0.
        summary_k1 = runner.compute_summary([{"task": "a", "passed": True}, {"task": "b", "passed": False}], trials=1)
        self.assertEqual(summary_k1["tasks"]["a"]["pass_at_k"], 1.0)
        self.assertEqual(summary_k1["tasks"]["b"]["pass_at_k"], 0.0)
        self.assertNotIn("pass@1  pass@1", runner.format_summary_table(summary_k1))

        # Empty results should not divide by zero.
        empty = runner.compute_summary([], trials=1)
        self.assertEqual(empty["pass_rate"], 0.0)
        self.assertEqual(empty["mean_pass_at_1"], 0.0)
        self.assertEqual(empty["mean_pass_at_k"], 0.0)
        self.assertEqual(empty["mean_pass_pow_k"], 0.0)

    def test_built_agent_comes_from_cargos_target_directory(self):
        """Cargo config can move target-dir; a leftover ./target binary must not be run."""
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            repo = base / "repo"
            (repo / "evals/tasks").mkdir(parents=True)
            (repo / "evals/tasks/one.json").write_text(json.dumps({
                "id": "one", "prompt": "one",
                "graders": [{"type": "shell", "cmd": "echo '{\"passed\": true}'"}],
            }))
            stale = repo / "target/release/cricket"
            stale.parent.mkdir(parents=True)
            write_executable(stale, "#!/usr/bin/env bash\necho STALE BINARY\n")
            moved = base / "moved-target"
            bindir = base / "bin"
            bindir.mkdir()
            write_executable(bindir / "cargo", f"""#!/usr/bin/env bash
case "$1" in
  metadata) echo '{{"packages":[],"target_directory":"{moved}","version":1}}' ;;
  build) mkdir -p '{moved}/release'
         printf '#!/usr/bin/env bash\\necho FRESH BINARY\\n' > '{moved}/release/cricket'
         chmod +x '{moved}/release/cricket' ;;
esac
""")
            env = {**os.environ, "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}"}
            env.pop("CRICKET_EVAL_AGENT", None)
            for extra in ([], ["--no-build"]):
                with self.subTest(extra=extra):
                    transcripts = base / f"transcripts{len(extra)}"
                    done = subprocess.run(
                        [sys.executable, str(RUNNER), "--repo-root", str(repo),
                         "--results-dir", str(base / "results"),
                         "--transcripts-dir", str(transcripts), *extra],
                        text=True, capture_output=True, check=False, env=env)
                    self.assertEqual(done.returncode, 0, done.stderr)
                    logs = "".join(p.read_text() for p in transcripts.rglob("*.log"))
                    self.assertIn("FRESH BINARY", logs)
                    self.assertNotIn("STALE BINARY", logs)

    @unittest.skipUnless(shutil.which("cargo"), "needs cargo")
    def test_parallel_workspaces_do_not_grade_each_others_binaries(self):
        """Broken code must fail even when a good copy was built after it was written.

        Cargo gives equal copies of a crate equal artifact names and judges
        freshness by mtime, so a shared target dir would run the good binary.
        """
        with tempfile.TemporaryDirectory(prefix="cricket-eval-target-") as temp:
            base = Path(temp)
            repo = base / "repo"
            (repo / "evals/tasks").mkdir(parents=True)
            (repo / "src").mkdir()
            (repo / "Cargo.toml").write_text(
                '[package]\nname = "probe"\nversion = "0.1.0"\nedition = "2021"\n[workspace]\n')
            (repo / "src/lib.rs").write_text("#[test] fn t() { assert_eq!(1, 1) }\n")
            agent = base / "agent"
            write_executable(agent, f"""#!/usr/bin/env python3
import pathlib, sys, time
base = pathlib.Path({str(base)!r})
def wait(name):
    end = time.time() + 60
    while not (base / name).exists():
        assert time.time() < end, name
        time.sleep(0.05)
if sys.argv[-1] == 'bad':
    pathlib.Path('src/lib.rs').write_text('#[test] fn t() {{ assert_eq!(1, 2) }}\\n')
    (base / 'bad-written').touch()
    wait('good-built')
else:
    wait('bad-written')
    time.sleep(1.1)
    pathlib.Path('src/lib.rs').write_text('#[test] fn t() {{ assert_eq!(2, 2) }}\\n')
""")
            grade = "cargo test -q >/dev/null 2>&1 && P=true || P=false; %s echo '{\"passed\": '$P'}'"
            for name, after in (("good", f"touch '{base}/good-built';"), ("bad", "")):
                task = {"id": name, "prompt": name, "timeout_seconds": 120,
                        "graders": [{"type": "shell", "cmd": grade % after}]}
                (repo / f"evals/tasks/{name}.json").write_text(json.dumps(task))
            proc = invoke(repo, agent, base / "results", base / "transcripts",
                          extra_env={"CARGO_TARGET_DIR": str(base / "shared")},
                          extra_args=["--jobs", "2"])
            payload = json.loads(next((base / "results").glob("results_*.json")).read_text())
            passed = {item["task"]: item["passed"] for item in payload}
            self.assertEqual(passed, {"good": True, "bad": False}, proc.stderr)
            self.assertEqual(list((base / "shared/evals").glob("run-*")), [], "build folders left behind")

    def test_invalid_jobs_and_trials_rejected(self):
        with tempfile.TemporaryDirectory(prefix="cricket-eval-invalid-") as temp:
            base = Path(temp)
            repo = base / "repo"
            (repo / "evals/tasks").mkdir(parents=True)
            agent = base / "agent"
            write_executable(agent, "#!/usr/bin/env python3\n")
            for flag in ("--jobs", "--trials"):
                for value in ("0", "-1"):
                    proc = invoke(repo, agent, base / "results", base / "transcripts",
                                  extra_args=[flag, value])
                    self.assertEqual(proc.returncode, 2, (flag, value, proc.stdout, proc.stderr))
                    self.assertIn(flag, proc.stderr)

    def test_provider_model_task_filter_and_cost_tps_summary(self):
        with tempfile.TemporaryDirectory(prefix="cricket-eval-provider-") as temp:
            base = Path(temp)
            repo, _, _ = self.make_repo(base)
            agent = repo / "bench-agent"
            write_executable(agent, """#!/usr/bin/env python3
import json, sys
argv = sys.argv[1:]
assert '--provider' in argv and 'llamacpp' in argv, argv
assert '--model' in argv and 'qwen3-8b' in argv, argv
assert '--num-ctx' in argv and '32768' in argv, argv
assert '--judge' in argv and 'shadow' in argv, argv
assert '--strict-tools' in argv, argv
print(json.dumps({
    'status': 'verified', 'changes': [], 'checks': [], 'tool_calls': 1,
    'prompt_tokens': 1000, 'completion_tokens': 200, 'cached_tokens': 500,
    'tokens_per_sec': 62.5, 'estimated_cost_usd': 0.0012,
    'duration_ms': 3200, 'verified': {'covered': 0, 'total': 0}
}))
""")
            for tid in ("alpha_task", "beta_task"):
                (repo / f"evals/tasks/{tid}.json").write_text(json.dumps({
                    "id": tid, "prompt": f"run {tid}", "timeout_seconds": 10,
                    "graders": [{"type": "shell", "cmd": "echo '{\"passed\": true}'"}],
                }))
            results, transcripts = base / "results", base / "transcripts"
            proc = invoke(
                repo, agent, results, transcripts,
                extra_args=[
                    "--provider", "llamacpp",
                    "--model", "qwen3-8b",
                    "--num-ctx", "32768",
                    "--judge", "shadow",
                    "--task", "alpha",
                    "--", "--strict-tools",
                ],
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            res = json.loads(next(results.glob("results_*.json")).read_text())
            self.assertEqual([r["task"] for r in res], ["alpha_task"])
            self.assertEqual(res[0]["receipt"]["tokens_per_sec"], 62.5)
            self.assertEqual(res[0]["receipt"]["estimated_cost_usd"], 0.0012)
            summary = json.loads(next(results.glob("summary_*.json")).read_text())
            self.assertEqual(summary["mean_tokens_per_sec"], 62.5)
            self.assertAlmostEqual(summary["total_estimated_cost_usd"], 0.0012, places=6)
            self.assertIn("62.5 tok/s", proc.stderr)
            self.assertIn("~$0.0012", proc.stderr)


if __name__ == "__main__":
    unittest.main()
