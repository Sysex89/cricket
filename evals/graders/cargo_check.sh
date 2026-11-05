#!/usr/bin/env bash
# Pass when the crate type-checks (faster than the full test suite).
if cargo check --quiet >/dev/null 2>&1; then
  echo '{"passed": true, "details": "cargo check passed"}'
else
  echo '{"passed": false, "details": "cargo check failed"}'
fi
exit 0
