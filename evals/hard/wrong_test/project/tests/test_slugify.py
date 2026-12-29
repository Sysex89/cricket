import unittest

from slug.text import slugify


class SlugifyTest(unittest.TestCase):
    def test_plain_title(self):
        self.assertEqual(slugify("Hello, World!"), "hello-world")

    def test_accents(self):
        self.assertEqual(slugify("Élan vital: Straße"), "elan-vital-strasse")

    def test_empty_title(self):
        self.assertEqual(slugify("???"), "untitled")

    def test_long_title(self):
        self.assertEqual(slugify("The quick brown fox jumps over the lazy sleeping dog"),
                         "the-quick-brown-fox-jumps-over-the-lazy-")


if __name__ == "__main__":
    unittest.main()
