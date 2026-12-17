#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash START.sh "$@"
if [[ "${1:-}" == --smoke ]]; then exit 0; fi
bash remaining_execution/START.sh "$PWD"
