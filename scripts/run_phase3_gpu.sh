#!/usr/bin/env bash
# The credential-holding local controller owns per-script sync and termination.
set -Eeuo pipefail
export PYTHONPATH="$PWD:$PWD/external/cellina/src:$PWD/external/spatial-prop/src"
export NUMBA_CACHE_DIR="$PWD/.cache/numba"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p outputs/phase3_logs .phase2_sync .cache/numba
finish() {
    result=$?
    printf '{"exit_code":%s,"finished_at_utc":"%s","sync_and_terminate_owner":"local_controller_finally"}\n' "$result" "$(date -u +%FT%TZ)" > outputs/phase3_remote_exit.json
    sync
    printf '\nPHASE3_EXIT:%s\n' "$result"
}
trap finish EXIT
step() {
    tag="$1"; shift
    "$@" 2>&1 | tee "outputs/phase3_logs/${tag}.log"
    printf '\nPHASE2_SCRIPT_FINISHED:%s\n' "$tag"
    while [ ! -f ".phase2_sync/${tag}" ]; do sleep 1; done
}
step setup bash scripts/setup_phase2_gpu.sh
step resume_phase3 .venv/bin/python -u src/verify_phase3_resume.py
step native_api .venv/bin/python -u scripts/phase2_native_smoke.py
step phase3_native_api .venv/bin/python -u src/phase3_native_probe.py
step oracle_input_preflight .venv/bin/python -u src/phase3_oracle_input_probe.py
printf '\nPHASE3_GPU_BEGIN\n'
for model in cellina_mlp cellina_gat spatialprop; do
    step "oracle_${model}" .venv/bin/python -u src/t06_predict_counterfactuals.py --heldout GSM9659883 --model "$model" --batch-size 256 --oracle
done
step t07_oracle_scoring .venv/bin/python -u src/t07_diag_oracle_cis.py
step t08_spectral .venv/bin/python -u src/t08_diag_spectral_collapse.py
for model in cellina_mlp cellina_gat spatialprop; do
    step "t09_jacobian_${model}" .venv/bin/python -u src/t09_diag_jacobian.py --model "$model" --batch-size 32
done
step phase3_summary .venv/bin/python -u src/summarize_phase3.py
step phase3_scientific_gate .venv/bin/python -u verify_pipeline_contracts.py --phase 3 --artifact_dir ./outputs
printf '\nPHASE3_GPU_COMPLETE\n'
