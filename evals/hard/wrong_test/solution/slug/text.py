import re
import unicodedata

MAX_LENGTH = 40


def slugify(title: str) -> str:
    text = unicodedata.normalize("NFKD", title.lower().replace("\u00df", "ss"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    slug = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    if len(slug) > MAX_LENGTH:
        head, hyphen, _ = slug[: MAX_LENGTH + 1].rpartition("-")
        slug = head if hyphen else slug[:MAX_LENGTH]
    return slug or "untitled"
