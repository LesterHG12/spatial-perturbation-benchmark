#!/usr/bin/env bash
#SBATCH --job-name=spac-predict-repair
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=spac-predict-repair-%j.log

set -euo pipefail
input_dir="${SPAC_INPUT_DIR:-$HOME/orcd/scratch/spac-mit-smoke}"
results="${SPAC_RESULTS_DIR:-$HOME/orcd/scratch/spac-indomain/results}"
cd "${SLURM_SUBMIT_DIR:?Submit from the unpacked prediction repair directory}"
sha256sum --check CODE_SHA256SUMS
( cd "$input_dir" && sha256sum --check SHA256SUMS )
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export NUMBA_CACHE_DIR="$PWD/.numba-cache"
python="$HOME/orcd/scratch/spac-env/bin/python"

failed=0
for model in cellina_mlp cellina_gat refspatialvae; do
    folder="$results/training/M003/$model"
    if [[ -s "$folder/prediction_audit.json" && -s "$folder/ring_predictions.npz" && -s "$folder/benchmark.csv" ]]; then
        printf '%s already has completed prediction artifacts.\n' "$model"
        continue
    fi
    printf 'Recovering M003 predictions for %s from its saved checkpoint.\n' "$model"
    if ! "$python" -u -m src.predict_spac_indomain \
        --input-dir "$input_dir" --out-dir "$results" \
        --heldout M003 --model "$model" --lr-panel "$PWD/lr_panel.npz"; then
        printf 'Predictor did not complete for %s.\n' "$model" >&2
        failed=1
    fi
done
exit "$failed"
