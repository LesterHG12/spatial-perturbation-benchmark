#!/usr/bin/env bash
set -Eeuo pipefail
export PIP_NO_CACHE_DIR=1
export UV_CACHE_DIR="$PWD/.cache/uv"
export NUMBA_CACHE_DIR="$PWD/.cache/numba"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p outputs .cache/numba
python3 -m pip install --quiet --no-cache-dir uv
python3 -m uv python install 3.12
python3 -m uv venv --python 3.12 --seed .venv
.venv/bin/python -m pip install --quiet --no-cache-dir 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
.venv/bin/python -m pip install --quiet --no-cache-dir 'numpy==2.2.6' 'pandas==2.3.0' 'scipy==1.15.3' 'anndata==0.13.2' 'scvi-tools==1.3.3' 'torch-geometric==2.6.1' 'numba==0.61.2' pyarrow h5py scikit-learn pyyaml session-info rich threadpoolctl matplotlib tqdm
.venv/bin/python -m pip install --quiet --no-cache-dir --only-binary=:all: torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
.venv/bin/python -m pip install --quiet --no-cache-dir --no-deps ./external/cellina ./external/spatial-prop
.venv/bin/python -m pip freeze > outputs/phase2_requirements_freeze.txt
.venv/bin/python - <<'PY'
import json,platform,torch,importlib.metadata as m
from pathlib import Path
assert torch.cuda.is_available() and torch.cuda.device_count()==1
assert torch.cuda.get_device_properties(0).total_memory>=35*2**30
report={'python':platform.python_version(),'gpu':torch.cuda.get_device_name(0),'gpu_count':torch.cuda.device_count(),
        'cuda':torch.version.cuda,'gpu_memory_bytes':torch.cuda.get_device_properties(0).total_memory,
        'full_count_residency':'pod host RAM; only current training targets copied to CUDA',
        'packages':{p:m.version(p) for p in ['torch','torch-geometric','torch-sparse','torch-scatter','numpy','pandas','scvi-tools','anndata','cellina','spatial-gnn']}}
Path('outputs/phase2_runtime_environment.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
PY
