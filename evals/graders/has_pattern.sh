#!/bin/bash
FILE="$1"
PATTERN="$2"
if [ -z "$FILE" ] || [ -z "$PATTERN" ]; then
  echo '{"passed": false, "details": "missing args"}'
  exit 0
fi
if grep -q -E "$PATTERN" "$FILE"; then
  echo "{\"passed\": true, \"details\": \"pattern found\"}"
  exit 0
fi
echo "{\"passed\": false, \"details\": \"pattern not found\"}"
