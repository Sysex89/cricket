#!/usr/bin/env bash
# Pass when the built binary advertises a tool with the given name in --list-tools.
NAME="$1"
if [ -z "$NAME" ]; then
  echo '{"passed": false, "details": "missing tool name"}'
  exit 0
fi
if cargo run --quiet -- --list-tools 2>/dev/null | grep -q -E "^  ${NAME}:"; then
  echo '{"passed": true, "details": "tool listed"}'
else
  echo '{"passed": false, "details": "tool not listed or build failed"}'
fi
exit 0
