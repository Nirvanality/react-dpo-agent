#!/usr/bin/env bash
# Run the paired held-out experiment; use a fresh output folder for a new protocol.
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/config.yaml}"
if (( $# > 0 )); then shift; fi
MODEL_DIR="${MODEL_DIR:-$(python -c 'import sys,yaml;print(yaml.safe_load(open(sys.argv[1]))["paths"]["models_dir"])' "$CONFIG")}"
HOTPOT_FILE="${HOTPOT_FILE:-$(python -c 'import sys;from src.utils import load_config,resolve_path;p=sys.argv[1];print(resolve_path(p,load_config(p),"hotpotqa_file"))' "$CONFIG")}"
STUDY_DIR="${STUDY_DIR:-experiments/new_run}"
MSAGENT_DEV="${MSAGENT_DEV:-data/msagent_bench_dev.jsonl}"
python -m scripts.audit_msagent "$MSAGENT_DEV" "$STUDY_DIR/msagent_audit.json"
python -u -m src.course_study --config "$CONFIG" --model "$MODEL_DIR" --hotpot "$HOTPOT_FILE" --out "$STUDY_DIR" "$@"
python -m scripts.summarize_study "$STUDY_DIR"