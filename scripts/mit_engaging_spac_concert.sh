#!/usr/bin/env bash
#SBATCH --job-name=spac-concert
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=spac-concert-%A-%a.log

set -euo pipefail
input_dir="${SPAC_INPUT_DIR:-$HOME/orcd/scratch/spac-mit-smoke}"
cd "${SLURM_SUBMIT_DIR:?Submit from the unpacked CONCERT code directory}"
sha256sum --check CODE_SHA256SUMS
( cd "$input_dir" && sha256sum --check SHA256SUMS )
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export NUMBA_CACHE_DIR="$PWD/.numba-cache"
python="$HOME/orcd/scratch/spac-env/bin/python"
mice=(M001 M002 M003)
case "${1:-}" in
    pilot)
        "$python" -u -m src.spac_indomain_concert --input-dir "$input_dir" --out-dir "$PWD/results" \
            --heldout M003 --epochs 3 --pilot
        ;;
    full)
        index="${SLURM_ARRAY_TASK_ID:?Submit full CONCERT as --array=0-2%1}"
        "$python" -u -m src.spac_indomain_concert --input-dir "$input_dir" --out-dir "$PWD/results" \
            --heldout "${mice[index]}"
        ;;
    *)
        printf 'Use pilot for timing or full with --array=0-2%%1.\n' >&2
        exit 2
        ;;
esac
