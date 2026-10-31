#!/usr/bin/env python3
"""Check a source test attribute and the compiled test harness listing."""

import json
import re
import subprocess
import sys
from pathlib import Path


def strip_comments_and_strings(source: str) -> str:
    """Blank comments/strings while preserving line positions for simple Rust matching."""
    out = list(source)
    i = 0
    n = len(source)
    while i < n:
        if source.startswith("//", i):
            end = source.find("\n", i)
            end = n if end < 0 else end
            for j in range(i, end):
                out[j] = " "
            i = end
            continue
        if source.startswith("/*", i):
            start, depth = i, 1
            i += 2
            while i < n and depth:
                if source.startswith("/*", i):
                    depth += 1
                    i += 2
                elif source.startswith("*/", i):
                    depth -= 1
                    i += 2
                else:
                    i += 1
            for j in range(start, i):
                if out[j] != "\n":
                    out[j] = " "
            continue
        # Raw strings: r###"..."### (and byte raw strings br###"..."###).
        raw_start = i
        if source.startswith("br", i):
            quote_at = i + 2
        elif source.startswith("r", i):
            quote_at = i + 1
        else:
            quote_at = -1
        if quote_at >= 0:
            cursor = quote_at
            while cursor < n and source[cursor] == "#":
                cursor += 1
            if cursor < n and source[cursor] == '"':
                hashes = cursor - quote_at
                end_marker = '"' + "#" * hashes
                end = source.find(end_marker, cursor + 1)
                end = n if end < 0 else end + len(end_marker)
                for j in range(raw_start, end):
                    if out[j] != "\n":
                        out[j] = " "
                i = end
                continue
        if source[i] == '"':
            start = i
            i += 1
            escaped = False
            while i < n:
                char = source[i]
                i += 1
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    break
            for j in range(start, i):
                if out[j] != "\n":
                    out[j] = " "
            continue
        i += 1
    return "".join(out)


def main() -> int:
    if len(sys.argv) != 3:
        print(json.dumps({"passed": False, "details": "usage: has_test.sh FILE TESTNAME"}))
        return 0
    file_arg, test_name = sys.argv[1:]
    path = Path(file_arg)
    try:
        source_file = path.resolve(strict=True)
        source_file.relative_to(Path.cwd().resolve())
        source = strip_comments_and_strings(source_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(json.dumps({"passed": False, "details": f"cannot read source file: {exc}"}))
        return 0

    name_re = re.escape(test_name)
    source_pattern = re.compile(
        r"(?m)^\s*#\s*\[\s*test\s*\]\s*\n"
        r"(?:\s*#\s*\[[^\n]*\]\s*\n)*"
        r"\s*(?:(?:pub(?:\([^)]*\))?)\s+)?(?:async\s+)?fn\s+" + name_re + r"\s*\("
    )
    if not source_pattern.search(source):
        print(json.dumps({"passed": False, "details": f"no #[test] function named {test_name} in {file_arg}"}))
        return 0

    try:
        result = subprocess.run(["cargo", "test", "--", "--list"], cwd=Path.cwd(),
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                check=False)
    except OSError as exc:
        print(json.dumps({"passed": False, "details": f"could not list compiled tests: {exc}"}))
        return 0
    listed = any(
        line.endswith(": test")
        and line[:-6].split("::")[-1] == test_name
        for line in result.stdout.splitlines()
    )
    passed = result.returncode == 0 and listed
    details = (f"compiled test {test_name} found" if passed else
               f"compiled test {test_name} not found (cargo test -- --list exited {result.returncode})")
    print(json.dumps({"passed": passed, "details": details}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
