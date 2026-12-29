# Slugs

`slugify(title)` turns a title into the last part of a web address.

1. Letters become lower case. Accents are dropped: `É` becomes `e`. `ß` becomes `ss`.
2. Every run of characters other than `a`-`z` and `0`-`9` becomes one hyphen.
3. A slug never starts or ends with a hyphen.
4. A slug has at most 40 characters. A longer one is cut after the last whole word
   that fits. If the first word alone is longer than 40 characters, it is cut at 40.
5. If nothing is left, the slug is `untitled`.
