#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${1:-$PWD}"
ROOT="$(cd "$ROOT" && pwd)"
PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then PY=python3; fi
"$PY" -c 'import pandas,numpy,statsmodels'
"$PY" "$HERE/analyse.py" --root "$ROOT"
"$PY" "$HERE/covariance.py" "$ROOT"
"$PY" - "$ROOT" <<'PYCODE'
import pathlib,sys,zipfile
r=pathlib.Path(sys.argv[1])
with zipfile.ZipFile(r/'ADDITIONAL_RESULTS.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in (r/'additional_checks').glob('*'):
  if p.is_file():z.write(p,p.relative_to(r))
print(r/'ADDITIONAL_RESULTS.zip')
PYCODE
