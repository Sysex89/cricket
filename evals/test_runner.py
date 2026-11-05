import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


RUNNER = Path(__file__).with_name("runner.py")


def write_executable(path, contents):
    path.write_text(contents)
    path.chmod(0o755)


def invoke(repo, agent, results, transcripts, *, extra_env=None):
    env = os.environ.copy()
    env.update(extra_env or {})
    return subprocess.run(
        [sys.executable, str(RUNNER), "--repo-root", str(repo), "--agent", str(agent),
         "--results-dir", str(results), "--transcripts-dir", str(transcripts)],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, env=env,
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
            payload = json.loads(next(results.glob("*.json")).read_text())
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
            result = json.loads(next((base / "results").glob("*.json")).read_text())[0]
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
            result = json.loads(next((base / "results").glob("*.json")).read_text())[0]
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
            payload = json.loads(next(results.glob("*.json")).read_text())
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
            result = json.loads(next(results.glob("*.json")).read_text())[0]
            self.assertEqual(result["agent_exit"], 9)
            self.assertTrue(result["graders"][0]["passed"])
            self.assertFalse(result["passed"])
            self.assertIn("agent failed after writing", Path(result["transcript"]).read_text())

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
            result = json.loads(next(results.glob("*.json")).read_text())[0]
            self.assertEqual(result["agent_exit"], 124)
            time.sleep(1.0)
            self.assertFalse(marker.exists(), "timed-out child process survived its agent process group")


if __name__ == "__main__":
    unittest.main()
