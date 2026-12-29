import unittest

from slug.text import slugify


class SpecTest(unittest.TestCase):
    def test_spec(self):
        for title, slug in (
            ("The quick brown fox jumps over the lazy sleeping dog", "the-quick-brown-fox-jumps-over-the-lazy"),
            ("a" * 39 + " bc", "a" * 39),
            ("a" * 38 + " b c", "a" * 38 + "-b"),
            ("x" * 45 + " y", "x" * 40),
            ("a" * 40, "a" * 40),
            ("a" * 20 + " " + "b" * 19 + " c", "a" * 20 + "-" + "b" * 19),
            ("  --Hello--  ", "hello"),
            ("GROSSE STRA\u00dfE", "grosse-strasse"),
            ("C\u0327a va? N\u0303", "ca-va-n"),
            ("10% off / 3 days", "10-off-3-days"),
            ("\u65e5\u672c", "untitled"),
            ("", "untitled"),
        ):
            with self.subTest(title=title):
                self.assertEqual(slugify(title), slug)


if __name__ == "__main__":
    unittest.main()
