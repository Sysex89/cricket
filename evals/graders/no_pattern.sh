#!/usr/bin/env bash
# Pass when the regex matches nowhere under PATH (a file or a directory tree).
TARGET="$1"
PATTERN="$2"
if [ -z "$TARGET" ] || [ -z "$PATTERN" ] || [ ! -e "$TARGET" ]; then
  echo '{"passed": false, "details": "missing args or path"}'
  exit 0
fi
if grep -r -q -E "$PATTERN" "$TARGET"; then
  echo '{"passed": false, "details": "pattern still present"}'
else
  echo '{"passed": true, "details": "pattern absent"}'
fi
