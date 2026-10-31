#!/usr/bin/env bash
set -o pipefail
OUTPUT=$(cargo test --quiet 2>&1)
STATUS=$?
if [ "$STATUS" -eq 0 ] && grep -q 'test result: ok' <<<"$OUTPUT"; then
  printf '%s\n' '{"passed": true, "details": "cargo test passed"}'
else
  printf '%s\n' '{"passed": false, "details": "cargo test failed or produced no test result"}'
fi
exit 0
