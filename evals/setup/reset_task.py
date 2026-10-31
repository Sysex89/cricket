#!/usr/bin/env python3
"""Remove a task's expected result from its disposable source checkout."""

import re
import sys
from pathlib import Path


SOURCE = Path("src/tools/mod.rs")


def remove_test_function(text: str, name: str) -> str:
    match = re.search(r"(?m)^\s*#\[test\]\s*\n(?:\s*#\[[^\n]*\]\s*\n)*\s*fn\s+" +
                      re.escape(name) + r"\s*\([^)]*\)\s*\{", text)
    if not match:
        return text
    start = match.start()
    opening = text.find("{", match.start(), match.end())
    depth = 0
    in_string = False
    escaped = False
    for index in range(opening, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                end = index + 1
                if end < len(text) and text[end] == "\n":
                    end += 1
                return text[:start] + text[end:]
    raise RuntimeError(f"could not find end of test function {name}")


def main(task_id: str) -> None:
    text = SOURCE.read_text(encoding="utf-8")
    if task_id == "add_ignored_dir":
        # Remove only this entry, if present, leaving unrelated changes intact.
        text, _ = re.subn(r'(?m)^\s*"\.cargo",\s*\n', "", text, count=1)
    elif task_id == "fix_truncate_doc":
        # Delete the contiguous rustdoc block directly above the target function.
        text = re.sub(r"(?m)(?:^\s*///[^\n]*\n)+(?=pub fn truncate_output\b)", "", text, count=1)
    elif task_id == "add_test_for_parse_value":
        text = remove_test_function(text, "test_parse_value_int")
    else:
        raise ValueError(f"unknown task id: {task_id}")
    SOURCE.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: reset_task.py TASK_ID")
    main(sys.argv[1])
