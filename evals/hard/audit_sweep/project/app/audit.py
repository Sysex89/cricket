"""The audit log. docs/AUDIT.md says who writes to it and when."""

entries = []


def record(user, action):
    entries.append((user, action))
