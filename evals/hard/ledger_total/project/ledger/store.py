"""Load entries from files."""

import csv

from ledger.parse import parse_row


def load(path):
    """Entries in the file, in the order their ids first appear."""
    entries = {}
    with open(path, newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            entry = parse_row(row)
            entries.setdefault(entry.id, entry)
    return list(entries.values())
