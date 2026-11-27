"""Final fail-fast T00 CPU gate; validates actual scientific inputs and import APIs."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONHASHSEED"] = "42"
os.environ["NUMBA_CACHE_DIR"] = str(__import__("pathlib").Path(".cache/numba").resolve())
import hashlib
import importlib
import json
from pathlib import Path
import random
import faulthandler
import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch
import yaml

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.backends.cudnn.deterministic = True


def main():
    faulthandler.dump_traceback_later(60, repeat=True)
    print("T00: validating annotated schema", flush=True)
    spec = yaml.safe_load(Path("experiment_spec.yaml").read_text())
    config = spec["datasets"]["primary_hippocampus_stereoseq"]
    a = ad.read_h5ad("data/hippo_stereoseq.h5ad", backed="r")
    report = {"task": "T00", "status": "running", "shape": list(a.shape), "compute": "local_cpu"}
    try:
        assert a.n_obs == config["n_cells"] == 229775
        assert len(a.uns["guide_loci"]) == config["n_loci"] == 18
        assert set(config["expected_anndata_schema"]["obs_required"]).issubset(a.obs.columns)
        assert not a.obs[config["expected_anndata_schema"]["obs_required"]].isna().any().any()
        assert a.obsm["spatial"].shape == (229775, 2) and a.obsm["spatial"].dtype == np.float32
        assert np.isfinite(a.obsm["spatial"]).all() and a.uns["spatial_units"] == "micrometers"
        assert a.X.dtype == np.int32
        assert np.array_equal(a.obs.guide_umi_count > 0, a.obs.is_perturbed)
        assert a.obs.mouse_id.nunique() == 3 and a.obs.section_id.nunique() == 4
        report["mouse_count_override"] = "3 GEO sample-level blocks, explicitly specified by user after deposited-data audit; original spec says 4 mice"
        # Independent row checks compare the final sparse matrix with source GEF records.
        row_checks = 0
        rng = np.random.default_rng(42)
        for source in sorted(Path("data/raw/geo").glob("*.gef")):
            print(f"T00: verifying 100 independent count rows from {source.name}", flush=True)
            sample = source.name.split("_")[0]
            rows = np.flatnonzero(a.obs.sample_id.to_numpy() == sample)
            with h5py.File(source) as handle:
                cells = handle["cellBin/cell"][:]
                names = handle["cellBin/gene"]["geneName"].astype(str)
                offsets = np.append(cells["offset"].astype(np.int64), len(handle["cellBin/cellExp"]))
                for row in rng.choice(len(cells), size=100, replace=False):
                    records = handle["cellBin/cellExp"][offsets[row]:offsets[row + 1]]
                    symbols = names[records["geneID"]]
                    keep = ~np.char.startswith(symbols, "sgrna_") & (symbols != "")
                    expected = pd.Series(records["count"][keep].astype(np.int32), index=symbols[keep])
                    # AnnData 0.13 singledispatch treats a numpy scalar as a generic
                    # index and materializes the entire matrix. Native int takes the row path.
                    actual = a.X[int(rows[row])].tocsr()
                    assert actual.nnz == len(expected)
                    assert np.array_equal(actual.data, expected.reindex(a.var_names[actual.indices]).to_numpy())
                    assert np.array_equal(a.obsm["spatial"][rows[row]], np.array([cells[row]["x"], cells[row]["y"]], np.float32) * 0.5)
                    row_checks += 1
        report["independently_verified_source_rows"] = row_checks
        report["imports"] = {}
        for module in ["scanpy", "torch_geometric", "liana", "cellina", "spatial_gnn.api.perturbation_api"]:
            print(f"T00: importing {module}", flush=True)
            imported = importlib.import_module(module)
            report["imports"][module] = "ok"
        from cellina import Cellina
        from spatial_gnn.api.perturbation_api import train_perturbation_model, predict_perturbation_effects
        assert callable(Cellina) and callable(train_perturbation_model) and callable(predict_perturbation_effects)
        lr = pd.read_parquet("data/processed/mouse_lr_consensus.parquet")
        regulons = pd.read_parquet("data/processed/mouse_tf_regulons.parquet")
        assert len(lr) > 0 and len(regulons) > 0
        assert "Sparc" in set(lr.ligand) and "Lrp1" in set(lr.receptor)
        assert regulons.directed.all()
        annotation = json.loads(Path("outputs/phase0_annotation_audit.json").read_text())
        assert annotation["status"] == "annotated"
        assert all(record["pass"] for record in annotation["marker_validation"].values())
        report["lr_pairs"] = len(lr)
        report["directed_regulon_edges"] = len(regulons)
        report["n_guide_positive_cells"] = int(a.obs.is_perturbed.sum())
        report["n_sections"] = a.obs.section_id.nunique()
        report["anatomical_region_counts"] = a.obs.anatomical_region.value_counts().to_dict()
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        a.file.close()
        Path("logs").mkdir(exist_ok=True)
        for location in ["logs/t00_data_audit.json", "outputs/t00_data_audit.json"]:
            Path(location).write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
