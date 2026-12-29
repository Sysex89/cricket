"""An in-memory stand-in for the database."""


class Database:
    def __init__(self):
        self.tables = {}

    def get(self, table, key):
        return self.tables.get(table, {}).get(key)

    def scan(self, table):
        return sorted(self.tables.get(table, {}).items())

    def put(self, table, key, record):
        self.tables.setdefault(table, {})[key] = record

    def delete(self, table, key):
        self.tables.get(table, {}).pop(key, None)
