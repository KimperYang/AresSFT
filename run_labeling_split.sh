#!/usr/bin/env bash

# Usage: ./run_labeling_split.sh [NUM_WORKERS] [OUTPUT_DIR]
# Example: ./run_labeling_split.sh 8 dataset

set -euo pipefail

NUM_WORKERS="${1:-8}"
OUTPUT_DIR="${2:-dataset}"
MODEL="${MODEL:-openai/gpt-oss-20b}"
TEMPERATURE="${TEMPERATURE:-0.0}"

TOTAL_SAMPLES=$(python - <<'PY'
from datasets import load_dataset
ds = load_dataset("Salesforce/APIGen-MT-5k", split="train")
print(len(ds))
PY
)

CHUNK_SIZE=$(( (TOTAL_SAMPLES + NUM_WORKERS - 1) / NUM_WORKERS ))

echo "Total samples: ${TOTAL_SAMPLES}"
echo "Workers: ${NUM_WORKERS}, chunk size: ${CHUNK_SIZE}"

for WORKER_ID in $(seq 0 $((NUM_WORKERS - 1))); do
  START=$((WORKER_ID * CHUNK_SIZE))
  if [ "${START}" -ge "${TOTAL_SAMPLES}" ]; then
    echo "Worker ${WORKER_ID}: start ${START} >= total ${TOTAL_SAMPLES}, skipping."
    continue
  fi
  END=$((START + CHUNK_SIZE))
  if [ "${END}" -gt "${TOTAL_SAMPLES}" ]; then
    END="${TOTAL_SAMPLES}"
  fi
  LOG_FILE="${OUTPUT_DIR}_worker_${WORKER_ID}.log"
  echo "Worker ${WORKER_ID}: processing range [${START}, ${END})"
  (
    python oss_reasoning_labeler.py \
      --output-dir "${OUTPUT_DIR}" \
      --model "${MODEL}" \
      --temperature "${TEMPERATURE}" \
      --start-index "${START}" \
      --end-index "${END}"
  ) >"${LOG_FILE}" 2>&1 &
done

wait
echo "All workers completed."
