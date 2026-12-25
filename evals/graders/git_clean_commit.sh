#!/usr/bin/env bash
# Pass when HEAD's subject equals SUBJECT and the working tree is clean.
SUBJECT="$1"
HEAD_SUBJECT=$(git log -1 --format=%s 2>/dev/null)
DIRTY=$(git status --porcelain 2>/dev/null)
if [ "$HEAD_SUBJECT" = "$SUBJECT" ] && [ -z "$DIRTY" ]; then
  python3 -c 'import json; print(json.dumps({"passed": True, "details": "committed and clean"}))'
else
  DIRTY_LABEL=$([ -n "$DIRTY" ] && echo yes || echo no)
  python3 -c 'import json, sys; print(json.dumps({"passed": False, "details": f"head={sys.argv[1]} dirty={sys.argv[2]}"}))' "$HEAD_SUBJECT" "$DIRTY_LABEL"
fi
exit 0
