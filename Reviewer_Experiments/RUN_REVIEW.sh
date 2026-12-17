#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "${1:?Usage: bash RUN_REVIEW.sh /path/to/Unified_Rerun}"
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=42
mkdir -p reviewer_results
for f in data/P1.csv.gz outputs/forecast_P1_sums.csv outputs/forecast_P2_sums.csv outputs/wp3_inference.csv; do test -f "$f" || { echo "Missing $f"; exit 1; }; done
python "$HERE/archive_review.py" "${P0_ARCHIVE:-$PWD/forecasting_results.zip}"
python "$HERE/interaction.py"
python "$HERE/inference.py" --root . --draws 20000
cp outputs/choices_P*.csv reviewer_results/
cp outputs/wp3_inference.csv reviewer_results/
python "$HERE/forecast_review.py" --workers "${WORKERS:-3}" --protocol P1
python - <<'PY'
import zipfile,pathlib
with zipfile.ZipFile('REVIEWER_RESULTS.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in pathlib.Path('reviewer_results').glob('*.csv'):z.write(f,f.as_posix())
PY
