"""Package the minimum portable code for Engaging's SPAC-seq jobs."""
import argparse
from pathlib import Path
import hashlib
import io
import tarfile

import anndata as ad
import h5py
import numpy as np
import pandas as pd


OUT = Path("outputs/spac_replication/gpu_indomain/mit_engaging")
SHARED = (
    "scripts/stage_spac_gpu_scoring.py",
    "src/phase2_graphs.py", "src/phase2_models.py", "src/phase2_runtime.py",
    "src/ref_spatial_vae.py", "src/spac_indomain.py",
    "src/t05_quality.py", "src/t05_train_observational_models.py", "src/trans_pools.py",
)


def lr_panel():
    with np.load(OUT.parent / "cohort_manifest.npz", allow_pickle=False) as cohort:
        genes = cohort["genes"]
    with h5py.File("data/processed/phase2_input.h5", "r") as source:
        full_genes = ad.io.read_elem(source["genes_all"]).astype(str)
    indices = pd.Index(full_genes).get_indexer(genes)
    assert (indices >= 0).all()
    with h5py.File("data/processed/phase3_input.h5", "r") as source:
        lr_mask = source["lr_mask"][:][indices]
    assert lr_mask.sum() == 1117 and len(genes) == 2787
    payload = io.BytesIO()
    np.savez_compressed(payload, genes=genes, lr_mask=lr_mask)
    return payload.getvalue()


def package(files, kind):
    payloads = {path.as_posix(): path.read_bytes().replace(b"\r\n", b"\n") for path in files}
    if kind in {"indomain", "prediction_repair"}:
        payloads["lr_panel.npz"] = lr_panel()
    manifest = "".join(f"{hashlib.sha256(value).hexdigest()}  {name}\n"
                       for name, value in sorted(payloads.items())).encode()
    payloads["CODE_SHA256SUMS"] = manifest
    archive = OUT / f"spac_mit_{kind}_code.tar.gz"
    temporary = archive.with_suffix(".partial")
    with tarfile.open(temporary, "w:gz") as bundle:
        for name, value in payloads.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(value)
            entry.mode = 0o644
            bundle.addfile(entry, io.BytesIO(value))
    with tarfile.open(temporary, "r:gz") as bundle:
        assert bundle.getnames() == list(payloads)
        for name, expected in payloads.items():
            assert bundle.extractfile(name).read() == expected
    temporary.replace(archive)
    print(f"Verified {len(payloads)} members in {archive} ({archive.stat().st_size:,} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-repair", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    common = list(map(Path, SHARED))
    base = ("src/predict_spac_indomain.py", "external/cellina/LICENSE")
    cellina = sorted(Path("external/cellina/src/cellina").rglob("*.py"))
    if args.prediction_repair:
        launcher = Path("scripts/mit_engaging_spac_predict_repair.sh")
        package([*common, launcher, *map(Path, base), *cellina], "prediction_repair")
        return
    package([*common, Path("scripts/mit_engaging_spac_indomain.sh"), *map(Path, base), *cellina], "indomain")
    concert = ("scripts/mit_engaging_spac_concert.sh", "src/spac_indomain_concert.py", "external/CONCERT/LICENSE")
    upstream = sorted(Path("external/CONCERT/models/concert_benchmark").glob("*.py"))
    package([*common, *map(Path, concert), *upstream], "concert")


if __name__ == "__main__":
    main()
