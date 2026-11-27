#!/usr/bin/env bash
# The remote EXIT trap records durable state. The local controller's finally
# handler downloads outputs and runs prime pods terminate, keeping credentials local.
set -Eeuo pipefail
export PYTHONPATH="$PWD:$PWD/external/cellina/src:$PWD/external/spatial-prop/src"
export NUMBA_CACHE_DIR="$PWD/.cache/numba"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p outputs/phase2_logs .phase2_sync .cache/numba
finish() {
    result=$?
    printf '{"exit_code":%s,"finished_at_utc":"%s","sync_and_terminate_owner":"local_controller_finally"}\n' "$result" "$(date -u +%FT%TZ)" > outputs/phase2_remote_exit.json
    sync
    printf '\nPHASE2_EXIT:%s\n' "$result"
}
trap finish EXIT
step() {
    tag="$1"; shift
    "$@" 2>&1 | tee "outputs/phase2_logs/${tag}.log"
    printf '\nPHASE2_SCRIPT_FINISHED:%s\n' "$tag"
    # Resume only after the controller has pulled every completed artifact.
    while [ ! -f ".phase2_sync/${tag}" ]; do sleep 1; done
}
step setup bash scripts/setup_phase2_gpu.sh
step native_api .venv/bin/python -u scripts/phase2_native_smoke.py
step phase3_native_api .venv/bin/python -u src/phase3_native_probe.py
step resume_validation .venv/bin/python -u src/phase2_resume.py verify
for heldout in GSM9659883 GSM8449354 GSM9659884; do
    for model in cellina_mlp cellina_gat spatialprop; do
        if .venv/bin/python src/phase2_resume.py has --model "$model" --heldout "$heldout"; then
            printf 'Retaining verified passed checkpoint: %s %s\n' "$model" "$heldout"
            continue
        fi
        step "train_${model}_${heldout}" .venv/bin/python -u src/t05_train_observational_models.py --heldout "$heldout" --model "$model" --epochs 100 --batch-size 1024
    done
done
for heldout in GSM9659883 GSM8449354 GSM9659884; do
    for model in cellina_mlp cellina_gat spatialprop; do
        extra=()
        if [ "$heldout" = GSM9659883 ]; then extra=(--capture-spectral); fi
        step "predict_${model}_${heldout}" .venv/bin/python -u src/t06_predict_counterfactuals.py --heldout "$heldout" --model "$model" --batch-size 256 "${extra[@]}"
    done
    step "predict_linear_cis_shift_${heldout}" .venv/bin/python -u src/t06_predict_counterfactuals.py --heldout "$heldout" --model linear_cis_shift --batch-size 256
done
step phase2_stage_complete .venv/bin/python -u -m src.complete_phase2_stage
step phase2_scoring .venv/bin/python -u src/t06_score_benchmark.py
step phase2_scientific_gate .venv/bin/python -u verify_pipeline_contracts.py --phase 2 --artifact_dir ./outputs --in_pod_phase_gate
printf '\nPHASE2_GPU_COMPLETE\n'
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
