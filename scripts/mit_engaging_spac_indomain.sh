#!/usr/bin/env bash
#SBATCH --job-name=spac-indomain
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=spac-indomain-%A-%a.log

set -euo pipefail
input_dir="${SPAC_INPUT_DIR:-$HOME/orcd/scratch/spac-mit-smoke}"
cd "${SLURM_SUBMIT_DIR:?Submit from the unpacked SPAC-seq code directory}"
sha256sum --check CODE_SHA256SUMS
( cd "$input_dir" && sha256sum --check SHA256SUMS )
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export NUMBA_CACHE_DIR="$PWD/.numba-cache"
python="$HOME/orcd/scratch/spac-env/bin/python"
models=(cellina_mlp cellina_gat refspatialvae)
mice=(M001 M002 M003)
case "${1:-}" in
    pilot)
        for model in "${models[@]}"; do
            "$python" -u -m src.spac_indomain --input-dir "$input_dir" --out-dir "$PWD/results" \
                --heldout M003 --model "$model" --epochs 3 --pilot
        done
        ;;
    full)
        index="${SLURM_ARRAY_TASK_ID:?Submit full training as --array=0-8%1}"
        mouse="${mice[index / 3]}"
        model="${models[index % 3]}"
        "$python" -u -m src.spac_indomain --input-dir "$input_dir" --out-dir "$PWD/results" \
            --heldout "$mouse" --model "$model"
        "$python" -u -m src.predict_spac_indomain --input-dir "$input_dir" --out-dir "$PWD/results" \
            --heldout "$mouse" --model "$model" --lr-panel "$PWD/lr_panel.npz"
        ;;
    *)
        printf 'Use pilot for timing or full with --array=0-8%%1.\n' >&2
        exit 2
        ;;
esac
