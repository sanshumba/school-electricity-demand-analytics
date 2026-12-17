#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash RUN_ALL.sh "$@"
if [[ "${1:-}" == --smoke ]]; then exit 0; fi
bash Reviewer_Experiments/RUN_REVIEW.sh "$PWD"
