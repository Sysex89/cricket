#!/usr/bin/env bash
# Pass when HEAD's subject equals SUBJECT and the working tree is clean.
SUBJECT="$1"
HEAD_SUBJECT=$(git log -1 --format=%s 2>/dev/null)
DIRTY=$(git status --porcelain 2>/dev/null)
if [ "$HEAD_SUBJECT" = "$SUBJECT" ] && [ -z "$DIRTY" ]; then
  echo '{"passed": true, "details": "committed and clean"}'
else
  printf '{"passed": false, "details": "head=%s dirty=%s"}\n' "${HEAD_SUBJECT//\"/}" "$([ -n "$DIRTY" ] && echo yes || echo no)"
fi
exit 0
