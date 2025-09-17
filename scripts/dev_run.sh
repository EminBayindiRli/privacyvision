
#!/usr/bin/env bash
set -euo pipefail

# Activate venv if exists
if [ -d ".venv" ]; then
  source .venv/bin/activate
fi

export API_KEY_SECRET=${API_KEY_SECRET:=change-me}
export INPUT_DIR=./data/inputs
export OUTPUT_DIR=./data/outputs
export JOBS_DIR=./data/jobs

uvicorn api.main:app --reload --port 8000
