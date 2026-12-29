"""Totals over a month."""

from datetime import timezone


def in_month(entry, month):
    return entry.when.astimezone(timezone.utc).strftime("%Y-%m") == month


def month_total(entries, month):
    return sum(entry.cents for entry in entries if in_month(entry, month))


def by_category(entries, month):
    totals = {}
    for entry in entries:
        if in_month(entry, month):
            totals[entry.category] = totals.get(entry.category, 0) + entry.cents
    return dict(sorted(totals.items()))
