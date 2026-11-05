#!/usr/bin/env bash
# Pass when the agent's final output matches an extended, case-insensitive regex.
PATTERN="$1"
if [ -z "$PATTERN" ] || [ -z "${EVAL_AGENT_OUTPUT:-}" ] || [ ! -f "$EVAL_AGENT_OUTPUT" ]; then
  echo '{"passed": false, "details": "missing pattern or EVAL_AGENT_OUTPUT"}'
  exit 0
fi
if grep -q -i -E "$PATTERN" "$EVAL_AGENT_OUTPUT"; then
  echo '{"passed": true, "details": "agent output matches"}'
else
  echo '{"passed": false, "details": "agent output does not match"}'
fi
