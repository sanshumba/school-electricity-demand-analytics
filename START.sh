#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=42
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p outputs logs
python verify.py
if [ ! -f data/.complete ]; then python preprocess.py inputs/source.zip data | tee logs/preprocess.log; touch data/.complete; fi
python smoke.py
if [ "${1:-}" = --smoke ]; then exit 0; fi
python forecast.py --workers "${WORKERS:-3}" | tee logs/forecast.log
python p0.py --workers "${WORKERS:-3}" | tee logs/p0.log
python scheduling.py | tee logs/schedule.log
for scenario in import_municipal export_municipal import_simplified export_simplified; do
 OUTPUT_DIR="outputs/recovery/$scenario" TARIFF_SCENARIO="$scenario" python remaining.py recovery | tee "logs/recovery_$scenario.log"
done
python remaining.py shock | tee logs/shock.log
python reconstruction.py
python report.py
python publication.py
