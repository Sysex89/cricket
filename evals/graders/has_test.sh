#!/bin/bash
FILE="$1"
TESTNAME="$2"
if [ -z "$FILE" ] || [ -z "$TESTNAME" ]; then
  echo '{"passed": false, "details": "missing args"}'
  exit 0
fi
if grep -n "#\[test\]" "$FILE" | grep -q -A 5 "$TESTNAME\|fn $TESTNAME"; then
  echo "{\"passed\": true, \"details\": \"found test $TESTNAME\"}"
  exit 0
fi
# More flexible search
if grep -n "fn $TESTNAME" "$FILE" >/dev/null 2>&1; then
  echo "{\"passed\": true, \"details\": \"found fn $TESTNAME\"}"
  exit 0
fi
echo "{\"passed\": false, \"details\": \"test $TESTNAME not found in $FILE\"}"
