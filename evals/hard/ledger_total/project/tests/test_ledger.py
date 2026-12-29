import unittest

from ledger.export import cents_per_day
from ledger.store import load
from ledger.summary import month_total


class MarchTest(unittest.TestCase):
    def setUp(self):
        self.entries = load("sample/march.csv")

    def test_total_matches_the_bank(self):
        self.assertEqual(month_total(self.entries, "2026-03"), 104321)

    def test_every_entry_is_loaded_once(self):
        self.assertEqual(len({e.id for e in self.entries}), len(self.entries))

    def test_a_plain_day_is_exported(self):
        self.assertEqual(cents_per_day(self.entries)["2026-03-24"], 6470)


if __name__ == "__main__":
    unittest.main()
