"""Data for other programs."""

import json


def cents_per_day(entries):
    days = {}
    for entry in entries:
        day = entry.when.strftime("%Y-%m-%d")
        days[day] = days.get(day, 0) + entry.cents
    return dict(sorted(days.items()))


def to_json(entries):
    return json.dumps(cents_per_day(entries), indent=2)
