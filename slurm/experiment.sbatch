#!/bin/bash
# Generic single-GPU job. Submit FROM THE REPOSITORY ROOT, passing the script + args:
#   sbatch slurm/experiment.sbatch src/run_study.py --device cuda
#   sbatch slurm/experiment.sbatch src/exp_ocr.py --engines gotocr
#
# Compute nodes are assumed offline: run `python src/prefetch.py` and
# `python src/prefetch_exp.py` on a node with internet first (they cache under src/).
#SBATCH --partition=H100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --job-name=insfusion
#SBATCH --output=slurm-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO"

# Caches default to src/ (resolved by each script); keep OCR + HF reads offline.
export DOCTR_CACHE_DIR="$REPO/src/doctr_cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=4

PYTHON="${PYTHON:-python}"
echo "host=$(hostname)  cmd: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PYTHON" "$@"
echo "== done =="
