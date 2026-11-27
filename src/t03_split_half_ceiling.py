"""Local CPU entry point for the user-calibrated T03 pipeline."""
import os
for variable in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[variable] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONHASHSEED"] = "42"
os.environ["MPLBACKEND"] = "Agg"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import random
import numpy as np
import torch
from threadpoolctl import threadpool_limits
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.backends.cudnn.deterministic = True
threadpool_limits(4)

from src.t03_calibrated_ceiling import main, plot_results


if __name__ == "__main__":
    main()
