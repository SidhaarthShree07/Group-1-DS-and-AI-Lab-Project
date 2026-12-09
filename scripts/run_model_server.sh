#!/usr/bin/env bash
# ContextGuard model endpoint (M6): start it and restart it whenever it stops.
# Author: Aaradhya (Group 1, DSAI Lab, IIT Madras BS Degree)
#
# Usage: bash scripts/run_model_server.sh <env file>
# The env file lives outside the repository and holds the settings (see docs/DEPLOYMENT_MODEL.md):
#   CG_PYTHON, CG_MODEL_PATH, CG_API_TOKEN, CG_PORT, CUDA_VISIBLE_DEVICES, optional CG_MEMORY_FRACTION, CG_BATCH_SIZE, CG_LOG
# The endpoint listens on 127.0.0.1 only: the job API on the same machine calls it; the browser never does.
set -u
ENV_FILE=${1:?usage: run_model_server.sh <env file>}
cd "$(dirname "$0")/.."
set -a; . "$ENV_FILE"; set +a
: "${CG_PYTHON:?set CG_PYTHON}" "${CG_MODEL_PATH:?set CG_MODEL_PATH}" "${CG_API_TOKEN:?set CG_API_TOKEN}" "${CG_PORT:?set CG_PORT}"
LOG=${CG_LOG:-model_server.log}
wait_s=5
while true; do
  start=$(date +%s)
  echo "$(date '+%F %T') starting the model endpoint on 127.0.0.1:$CG_PORT" >> "$LOG"
  "$CG_PYTHON" -m uvicorn src.service.model_server:app --host 127.0.0.1 --port "$CG_PORT" --workers 1 >> "$LOG" 2>&1
  code=$?
  echo "$(date '+%F %T') the model endpoint stopped (exit $code); restarting in $wait_s s" >> "$LOG"
  # a crash right after start (e.g. the GPU is full) backs off up to 5 minutes; a long run resets the wait
  if [ $(( $(date +%s) - start )) -gt 600 ]; then wait_s=5; else wait_s=$(( wait_s * 2 > 300 ? 300 : wait_s * 2 )); fi
  sleep "$wait_s"
done
