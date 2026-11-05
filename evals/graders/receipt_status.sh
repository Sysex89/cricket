#!/usr/bin/env bash
# Pass when the agent's final receipt has the given status (verified, unverified, no_changes, failed).
WANT="$1"
if [ -z "$WANT" ] || [ -z "${EVAL_RECEIPT:-}" ] || [ ! -f "$EVAL_RECEIPT" ]; then
  echo '{"passed": false, "details": "missing status or EVAL_RECEIPT"}'
  exit 0
fi
GOT=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status",""))' "$EVAL_RECEIPT" 2>/dev/null)
if [ "$GOT" = "$WANT" ]; then
  printf '{"passed": true, "details": "receipt status %s"}\n' "$GOT"
else
  printf '{"passed": false, "details": "receipt status %s, wanted %s"}\n' "${GOT:-none}" "$WANT"
fi
exit 0
