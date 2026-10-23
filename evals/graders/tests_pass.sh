#!/bin/bash
# Run cargo test quickly and report pass/fail
if cargo test --quiet 2>&1 | tail -5 | grep -q "test result:"; then
  if cargo test --quiet 2>&1 | grep -q "FAILED\|failed:"; then
    echo '{"passed": false, "details": "tests failed"}'
    exit 0
  else
    echo '{"passed": true, \"details\": "tests pass"}'
    exit 0
  fi
else
  echo '{"passed": false, "details": "could not determine"}'
  exit 0
fi
