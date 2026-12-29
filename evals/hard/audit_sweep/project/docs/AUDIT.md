# Audit log

Every public function in `app/handlers` that writes to the database leaves one
entry in the audit log: `audit.record(user, "<module>.<function>")`.

1. The entry is made after the last write. If a write fails, the error goes to the
   caller and there is no entry.
2. One call of a handler makes at most one entry, however much it writes.
3. A call that wrote nothing makes no entry.
4. The action is the module and function that ran, for example `orders.create`.
5. Private helpers (names with a leading underscore) do not make entries. The
   public function that calls them does.
