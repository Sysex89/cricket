#!/usr/bin/env python3
"""Pass when the doc comment on a Rust function mentions every word given.

Usage: doc_mentions.sh FILE FUNCTION WORD...
Line breaks, word order and case do not matter.
"""

import json
import re
import sys
from pathlib import Path


def doc_comment(source: str, function: str) -> str:
    """The `///` lines directly above the function; attributes may sit between."""
    lines = source.splitlines()
    for number, line in enumerate(lines):
        if re.match(r"\s*(pub(\([^)]*\))?\s+)?(async\s+)?fn\s+" + re.escape(function) + r"\b", line):
            doc = []
            for above in reversed(lines[:number]):
                above = above.strip()
                if above.startswith("///"):
                    doc.insert(0, above[3:].strip())
                elif not above.startswith("#["):
                    break
            return " ".join(doc)
    return ""


def main() -> None:
    if len(sys.argv) < 4:
        print(json.dumps({"passed": False, "details": "usage: doc_mentions.sh FILE FUNCTION WORD..."}))
        return
    file, function, *words = sys.argv[1:]
    try:
        doc = doc_comment(Path(file).read_text(encoding="utf-8"), function).lower()
    except OSError as exc:
        print(json.dumps({"passed": False, "details": f"cannot read source file: {exc}"}))
        return
    missing = [word for word in words if word.lower() not in doc]
    details = "all words found" if not missing else f"doc comment on {function} lacks: {', '.join(missing)}"
    print(json.dumps({"passed": not missing, "details": details}))


if __name__ == "__main__":
    main()
