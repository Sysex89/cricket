import tempfile
import unittest
from pathlib import Path

from ledger.export import cents_per_day
from ledger.store import load
from ledger.summary import by_category, month_total


def entries(*lines):
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "entries.csv"
        path.write_text("id,when,amount,category\n" + "\n".join(lines) + "\n")
        return load(path)


class LedgerRules(unittest.TestCase):
    def test_no_cent_is_lost(self):
        for text, cents in (("19.99", 1999), ("1.15", 115), ("-4.35", -435), ("-0.05", -5), ("1234567.89", 123456789)):
            with self.subTest(text=text):
                self.assertEqual(month_total(entries(f"x,2026-03-10T12:00:00+00:00,{text},a"), "2026-03"), cents)

    def test_months_are_utc_in_both_directions(self):
        self.assertEqual(month_total(entries("x,2026-03-31T23:00:00-02:00,5.00,a"), "2026-04"), 500)
        self.assertEqual(month_total(entries("x,2026-04-01T01:00:00+02:00,5.00,a"), "2026-03"), 500)

    def test_categories_use_the_same_month(self):
        self.assertEqual(by_category(entries("x,2026-03-31T23:00:00-02:00,5.00,A"), "2026-04"), {"a": 500})

    def test_exported_days_are_utc_too(self):
        self.assertEqual(cents_per_day(entries("x,2026-03-10T23:30:00-05:00,5.00,a")), {"2026-03-11": 500})

    def test_a_correction_replaces_every_field(self):
        got = entries("x,2026-03-10T12:00:00+00:00,5.00,a", "y,2026-03-10T12:00:00+00:00,1.00,a",
                      "x,2026-04-10T12:00:00+00:00,7.00,b")
        self.assertEqual(len(got), 2)
        self.assertEqual(month_total(got, "2026-03"), 100)
        self.assertEqual(by_category(got, "2026-04"), {"b": 700})


if __name__ == "__main__":
    unittest.main()
