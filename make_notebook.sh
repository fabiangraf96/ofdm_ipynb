#!/usr/bin/env bash
# Generates ofdm.ipynb from ofdm.py (the source of truth).
# Usage: ./make_notebook.sh [output.ipynb]   (default: ofdm.ipynb next to this script)
# Needs the packages from requirements.txt (activate your venv first).
# Steps: jupytext -> execute (hidden-test cells are the asserts) -> strip hidden-test cells
# and interactive outputs -> drop widget metadata.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HERE/ofdm.ipynb}"
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
mkdir -p "$(dirname "$OUT")"
cd "$HERE"

jupytext --to ipynb ofdm.py -o "$OUT"
MPLBACKEND=module://matplotlib_inline.backend_inline \
  jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=300 "$OUT"
jupyter nbconvert --to notebook --inplace "$OUT" \
  --TagRemovePreprocessor.enabled=True \
  --TagRemovePreprocessor.remove_cell_tags='{"hidden-test"}' \
  --TagRemovePreprocessor.remove_all_outputs_tags='{"interactive"}'
python - "$OUT" <<'PY'
import sys
import nbformat
nb = nbformat.read(sys.argv[1], as_version=4)
nb.metadata.pop("widgets", None)
nbformat.write(nb, sys.argv[1])
PY
echo "wrote $OUT"
