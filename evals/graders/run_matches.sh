#!/usr/bin/env bash
# Run CMD with bash and pass when its trimmed stdout equals EXPECTED exactly.
CMD="$1"
EXPECTED="$2"
if [ -z "$CMD" ]; then
  echo '{"passed": false, "details": "missing command"}'
  exit 0
fi
ACTUAL=$(timeout 30 bash -c "$CMD" 2>/dev/null)
STATUS=$?
ACTUAL=$(printf '%s' "$ACTUAL" | sed -e 's/[[:space:]]*$//')
EXPECTED=$(printf '%s' "$EXPECTED" | sed -e 's/[[:space:]]*$//')
if [ "$STATUS" -eq 0 ] && [ "$ACTUAL" = "$EXPECTED" ]; then
  echo '{"passed": true, "details": "output matched"}'
else
  printf '{"passed": false, "details": "exit %s, output differed"}\n' "$STATUS"
fi
exit 0
