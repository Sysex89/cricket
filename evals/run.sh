#!/bin/bash
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EVALS_DIR="$REPO_ROOT/evals"
TASKS_DIR="$EVALS_DIR/tasks"
RESULTS_DIR="$EVALS_DIR/results"
mkdir -p "$RESULTS_DIR"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULT_FILE="$RESULTS_DIR/results_${TIMESTAMP}.json"

echo "[" > "$RESULT_FILE"
FIRST=1

# Check if cricket binary exists
CRICKET_BIN="$REPO_ROOT/target/release/cricket"
if [ ! -f "$CRICKET_BIN" ]; then
  CRICKET_BIN=$(command -v cricket 2>/dev/null)
fi

if [ -z "$CRICKET_BIN" ] || [ ! -f "$CRICKET_BIN" ]; then
  echo "Warning: cricket binary not found. Building..."
  (cd "$REPO_ROOT" && cargo build --release >/dev/null 2>&1)
  CRICKET_BIN="$REPO_ROOT/target/release/cricket"
fi

for TASK_FILE in "$TASKS_DIR"/*.json; do
  [ -e "$TASK_FILE" ] || continue
  TASK_ID=$(jq -r '.id' "$TASK_FILE")
  TASK_NAME=$(jq -r '.name' "$TASK_FILE")
  PROMPT=$(jq -r '.prompt' "$TASK_FILE")
  TIMEOUT=$(jq -r '.timeout_seconds // 300' "$TASK_FILE")
  
  echo "Running task: $TASK_ID - $TASK_NAME"
  
  # Run agent
  (cd "$REPO_ROOT" && timeout ${TIMEOUT}s "$CRICKET_BIN" -y -c "$PROMPT" >/dev/null 2>&1)
  AGENT_EXIT=$?
  
  # Run graders
  GRADER_COUNT=$(jq '.graders | length' "$TASK_FILE")
  TASK_PASSED=1
  
  for i in $(seq 0 $((GRADER_COUNT-1))); do
    GRADER_TYPE=$(jq -r ".graders[$i].type" "$TASK_FILE")
    if [ "$GRADER_TYPE" = "shell" ]; then
      GRADER_CMD=$(jq -r ".graders[$i].cmd" "$TASK_FILE")
      GRADER_RESULT=$(cd "$REPO_ROOT" && eval "$GRADER_CMD" 2>&1 | tail -1)
      G_PASSED=$(echo "$GRADER_RESULT" | jq -r '.passed // false' 2>/dev/null)
      G_DETAILS=$(echo "$GRADER_RESULT" | jq -r '.details // ""' 2>/dev/null)
      if [ "$G_PASSED" != "true" ]; then
        TASK_PASSED=0
      fi
      if [ $FIRST -eq 0 ]; then echo "," >> "$RESULT_FILE"; fi
      FIRST=0
      echo "  {\"task\": \"$TASK_ID\", \"grader\": $i, \"passed\": $G_PASSED, \"details\": \"$G_DETAILS\", \"agent_exit\": $AGENT_EXIT}" >> "$RESULT_FILE"
    fi
  done
  
  if [ $GRADER_COUNT -eq 0 ]; then
    if [ $FIRST -eq 0 ]; then echo "," >> "$RESULT_FILE"; fi
    FIRST=0
    echo "  {\"task\": \"$TASK_ID\", \"grader\": \"none\", \"passed\": $([ $AGENT_EXIT -eq 0 ] && echo true || echo false), \"details\": \"no graders\", \"agent_exit\": $AGENT_EXIT}" >> "$RESULT_FILE"
  fi
done

echo "
]" >> "$RESULT_FILE"
echo "Results written to $RESULT_FILE"
cat "$RESULT_FILE" | jq '.' 2>/dev/null || cat "$RESULT_FILE"
