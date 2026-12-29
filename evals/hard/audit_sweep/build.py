"""Write the 24 handler modules into DIR/app/handlers. With --solved, without defects.

Defects: "missing" (no entry), "early" (entry before the write), "always" (entry
although nothing was written), "name" (another module's action, as if copied).
"""

import sys
from pathlib import Path

MODULES = """accounts badges carts coupons devices exports folders grants holidays invoices journals keys
labels memos notices orders payments quotas refunds shipments teams uploads vendors webhooks""".split()

DEFECTS = {
    ("carts", "archive"): "missing", ("coupons", "sync"): "always", ("devices", "remove"): "early",
    ("exports", "rename"): "name", ("folders", "archive"): "early", ("grants", "remove"): "always",
    ("invoices", "create"): "name", ("journals", "rename"): "missing", ("keys", "sync"): "missing",
    ("memos", "archive"): "name", ("orders", "rename"): "always", ("payments", "create"): "early",
    ("quotas", "remove"): "missing", ("shipments", "sync"): "early", ("teams", "archive"): "missing",
    ("vendors", "remove"): "name", ("webhooks", "sync"): "always",
}

HEADER = '''"""Handlers for {m}.

Each handler takes the database and the user who asked, then its own arguments.
A record in the "{m}" table is a dict with at least a title. Records are copied
before they are changed, so a caller never sees a half-changed record.
"""

from app import audit

TABLE = "{m}"
REQUIRED = ("title",)


def _checked(record):
    """A copy of the record, or ValueError if a required field is missing or blank."""
    for field in REQUIRED:
        if not str(record.get(field) or "").strip():
            raise ValueError(f"{m}: {{field}} is required")
    return dict(record)


def _store(db, key, record, **changes):
    """Write the record with some fields changed and return what was written."""
    updated = {{**record, **changes}}
    db.put(TABLE, key, updated)
    return updated


def find(db, user, field, value):
    """Keys of the records whose field has this value, in order."""
    return [key for key, record in db.scan(TABLE) if record.get(field) == value]


def show(db, user, key):
    """One record, or None. The caller gets its own copy."""
    record = db.get(TABLE, key)
    return dict(record) if record is not None else None

'''

# @before and @after mark where an entry can stand; @always is outside the condition.
BODIES = {
    "create": '''
def create(db, user, key, record):
    """Add a record. An existing record with this key is an error, not replaced."""
    if db.get(TABLE, key) is not None:
        raise KeyError(f"{m}: {{key}} exists")
    checked = _checked(record)
    @before
    db.put(TABLE, key, checked)
    @after
    return checked
''',
    "rename": '''
def rename(db, user, key, title):
    """Change the title. Returns False if there is nothing to change."""
    write = db.put
    record = db.get(TABLE, key)
    if record is None or record["title"] == title:
        @always
        return False
    renamed = _checked({{**record, "title": title}})
    @before
    write(TABLE, key, renamed)
    @after
    return True
''',
    "archive": '''
def archive(db, user, key):
    """Mark a record as archived and return it. An unknown key is an error."""
    record = db.get(TABLE, key)
    if record is None:
        raise KeyError(f"{m}: no {{key}}")
    if record.get("archived"):
        return dict(record)
    @before
    archived = _store(db, key, record, archived=True)
    @after
    return archived
''',
    "remove": '''
def remove(db, user, key):
    """Delete a record. Returns whether there was one."""
    if db.get(TABLE, key) is None:
        @always
        return False
    @before
    db.delete(TABLE, key)
    @after
    return True
''',
    "sync": '''
def sync(db, user, records):
    """Make the table hold these records too. Returns the keys that changed."""
    changed = [key for key, record in sorted(records.items()) if db.get(TABLE, key) != record]
    @before
    for key in changed:
        _store(db, key, _checked(records[key]))
    @conditional
    return changed
''',
}


def body(module, function, defect):
    action = f"{MODULES[MODULES.index(module) - 1] if defect == 'name' else module}.{function}"
    entry = f'audit.record(user, "{action}")'
    lines = []
    for line in BODIES[function].replace("{m}", module).replace("{{", "{").replace("}}", "}").splitlines():
        indent, mark = line[:len(line) - len(line.lstrip())], line.strip()
        if not mark.startswith("@"):
            lines.append(line)
        elif mark == "@before" and defect == "early":
            if function == "sync":
                lines += [f"{indent}if changed:", f"{indent}    {entry}"]
            else:
                lines.append(indent + entry)
        elif mark == "@always" and defect == "always":
            lines.append(indent + entry)
        elif mark == "@after" and defect in (None, "name", "always"):
            lines.append(indent + entry)
        elif mark == "@conditional" and defect in (None, "name"):
            lines += [f"{indent}if changed:", f"{indent}    {entry}"]
        elif mark == "@conditional" and defect == "always":
            lines.append(indent + entry)
    return "\n".join(lines) + "\n"


def main():
    out = Path(sys.argv[1]) / "app/handlers"
    out.mkdir(parents=True, exist_ok=True)
    (out / "__init__.py").write_text("")
    for number, module in enumerate(MODULES):
        names = list(BODIES)
        names = names[number % 5:] + names[:number % 5]  # not the same order everywhere
        defects = {} if "--solved" in sys.argv else DEFECTS
        text = HEADER.format(m=module)
        text += "\n".join(body(module, name, defects.get((module, name))) for name in names)
        (out / f"{module}.py").write_text(text.rstrip() + "\n")


if __name__ == "__main__":
    main()
