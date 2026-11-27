#!/usr/bin/env bash
#SBATCH --job-name=spac-env-setup
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=spac-env-setup-%j.log

set -euo pipefail
module load miniforge/25.11.0-0
ENV_DIR="$HOME/orcd/scratch/spac-env"
if [[ ! -x "$ENV_DIR/bin/python" ]]; then
    conda create -y -p "$ENV_DIR" python=3.12 pip
fi
PYTHON="$ENV_DIR/bin/python"
"$PYTHON" -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
"$PYTHON" -m pip install 'torch-geometric==2.6.1' 'torch-scatter==2.1.2' 'torch-sparse==0.6.18' -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
"$PYTHON" -m pip install 'scvi-tools==1.3.3' 'anndata==0.13.2' 'numpy==2.2.6' 'pandas==2.3.0' h5py scikit-learn
"$PYTHON" - <<'PY'
import anndata
import numpy
import pandas
import scvi
import torch
import torch_geometric
import torch_scatter
import torch_sparse

for package in (torch, torch_geometric, torch_scatter, torch_sparse, scvi, anndata, numpy, pandas):
    print(package.__name__, package.__version__, flush=True)
print("Environment import check passed.", flush=True)
PY
