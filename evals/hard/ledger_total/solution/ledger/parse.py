"""Turn the text of one CSV row into values."""

from datetime import datetime, timezone
from decimal import Decimal

from ledger.model import Entry


def parse_amount(text):
    """Euros as written by the bank ("-12.50") to cents."""
    return int(Decimal(text) * 100)


def parse_when(text):
    """The bank's timestamp, for example 2026-03-01T09:30:00+01:00."""
    return datetime.fromisoformat(text).astimezone(timezone.utc)


def parse_row(row):
    return Entry(
        id=row["id"].strip(),
        when=parse_when(row["when"].strip()),
        cents=parse_amount(row["amount"].strip()),
        category=row["category"].strip().lower(),
    )
