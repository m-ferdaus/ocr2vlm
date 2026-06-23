#!/usr/bin/env bash
# Regenerate every paper figure + table from the released results/ JSONs.
# No GPU, no model downloads — just matplotlib. Run from anywhere.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p src/out
cp results/*.json src/out/ 2>/dev/null || true
PYTHON="${PYTHON:-python}"
"$PYTHON" src/make_outputs.py
"$PYTHON" src/combine_exp.py
"$PYTHON" src/combine_sweep.py
echo "Figures + tables written to src/out/"
