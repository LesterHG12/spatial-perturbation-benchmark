#!/usr/bin/env bash
#SBATCH --job-name=spac-gpu-smoke
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=spac-gpu-smoke-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit the job with sbatch from the unpacked input directory}"

sha256sum --check SHA256SUMS
printf 'Job %s on %s\n' "$SLURM_JOB_ID" "$(hostname)"
printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

python3 - <<'PY'
from ctypes import CDLL, byref, c_int

driver = CDLL("libcuda.so.1")
status = driver.cuInit(0)
if status != 0:
    raise SystemExit(f"CUDA driver initialization failed with code {status}")

count = c_int()
status = driver.cuDeviceGetCount(byref(count))
if status != 0 or count.value != 1:
    raise SystemExit(f"Expected one visible CUDA device, got {count.value} (status {status})")
print("Passed: CUDA initialized with exactly one visible GPU.", flush=True)
PY
