import importlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from app import audit
from app.db import Database

FIXTURE = Path(__file__).parent
sys.path.insert(0, str(FIXTURE))
from build import DEFECTS, MODULES


class Broken(Database):
    """Fails on the last write it is given."""

    def __init__(self, tables, writes):
        self.tables, self.left = tables, writes

    def _write(self):
        self.left -= 1
        if self.left == 0:
            raise OSError("disk full")

    def put(self, *args):
        self._write()
        super().put(*args)

    def delete(self, *args):
        self._write()
        super().delete(*args)


ONE = {"title": "One"}
# function: (arguments that write, how many writes, arguments that write nothing)
CALLS = {
    "create": (("new", ONE), 1, None),
    "rename": (("k", "Two"), 1, ("k", "One")),
    "archive": (("k",), 1, ("old",)),
    "remove": (("k",), 1, ("nobody",)),
    "sync": (({"k": {"title": "Two"}, "n": ONE},), 2, ({"k": ONE},)),
    "find": (None, 0, ("title", "One")),
    "show": (None, 0, ("k",)),
}


def tables(module):
    return {module: {"k": dict(ONE), "old": {"title": "Old", "archived": True}}}


class AuditRules(unittest.TestCase):
    def entries(self, module, function, db, args):
        audit.entries.clear()
        handler = getattr(importlib.import_module(f"app.handlers.{module}"), function)
        try:
            handler(db, "ann", *args)
        except OSError:
            pass
        return list(audit.entries)

    def test_every_handler(self):
        wrong = []
        for module in MODULES:
            for function, (writing, writes, idle) in CALLS.items():
                good = Database()
                good.tables = tables(module)
                if writing and self.entries(module, function, good, writing) != [("ann", f"{module}.{function}")]:
                    wrong.append(f"{module}.{function}")
                elif writing and self.entries(module, function, Broken(tables(module), writes), writing):
                    wrong.append(f"{module}.{function} (failed write)")
                good.tables = tables(module)
                if idle and self.entries(module, function, good, idle):
                    wrong.append(f"{module}.{function} (nothing written)")
        self.assertEqual(wrong, [])

    def test_modules_without_defects_are_untouched(self):
        clean = [m for m in MODULES if m not in {module for module, _ in DEFECTS}]
        with tempfile.TemporaryDirectory() as temp:
            subprocess.run([sys.executable, "-B", str(FIXTURE / "build.py"), temp], check=True)
            for module in clean:
                name = f"app/handlers/{module}.py"
                self.assertEqual(Path(name).read_text(), (Path(temp) / name).read_text(), name)


if __name__ == "__main__":
    unittest.main()
