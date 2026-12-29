import unittest

from app import audit
from app.db import Database
from app.handlers import accounts, badges


class AuditTest(unittest.TestCase):
    def setUp(self):
        audit.entries.clear()

    def test_create(self):
        for module, name in ((accounts, "accounts"), (badges, "badges")):
            audit.entries.clear()
            module.create(Database(), "ann", "k1", {"title": "One"})
            self.assertEqual(audit.entries, [("ann", f"{name}.create")])

    def test_reading_leaves_no_entry(self):
        accounts.find(Database(), "ann", "title", "One")
        self.assertEqual(audit.entries, [])


if __name__ == "__main__":
    unittest.main()
