"""Apply the explicit user calibration and compute the non-gating neuronal cis sensitivity."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONHASHSEED"] = "42"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hashlib
import json
import shutil
import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch
from src.cis_qc import cis_gate, neuronal_lrrk2_qc, NEURONAL_TYPE_MAP
from verify_pipeline_contracts import assert_t02_cis_qc

np.random.seed(42)
torch.manual_seed(42)
torch.backends.cudnn.deterministic = True


def main():
    history = Path("outputs/history/t02_before_rank4_calibration")
    history.mkdir(parents=True, exist_ok=True)
    for name in ["t02_cis_qc.csv", "t02_cis_estimator_audit.json", "t02_ground_truth_audit.json"]:
        source = Path("outputs") / name
        if not (history / name).exists():
            shutil.copy2(source, history / name)
    audit = json.loads(Path("outputs/t02_ground_truth_audit.json").read_text())
    old_hashes = audit["trans_artifact_sha256_unchanged"]
    table = pd.read_csv("outputs/t02_cis_qc.csv")
    table = table[table.cohort == "single_targeting_guide_primary"].copy()
    gate = cis_gate(table)
    assert gate["passed"], "New cis calibration must be evaluated, not simply marked passed"
    with h5py.File("data/processed/hippo_curated.h5ad", "r") as handle:
        obs = ad.io.read_elem(handle["obs"])
        expression = ad.io.read_elem(handle["X"])
        guides = ad.io.read_elem(handle["obsm/guide_counts"])
        loci = ad.io.read_elem(handle["uns/guide_loci"]).astype(str)
        genes = ad.io.read_elem(handle["var"]).index
        summary, values, strata = neuronal_lrrk2_qc(expression, obs, guides, loci)
    values["gene"] = genes.astype(str)
    pd.DataFrame(values).to_parquet("data/processed/ground_truth_cis_Lrrk2_neuronal.parquet", index=False)
    pd.DataFrame(strata).to_csv("outputs/t02_cis_control_strata_neuronal.csv", index=False)
    table = pd.concat([table, pd.DataFrame([summary])], ignore_index=True)
    table.to_csv("outputs/t02_cis_qc.csv", index=False)
    assert_t02_cis_qc("outputs")
    for path, expected in old_hashes.items():
        with open(path, "rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
    cis_audit = json.loads(Path("outputs/t02_cis_estimator_audit.json").read_text())
    cis_audit.update({"gate": gate, "neuronal_sensitivity": summary, "neuronal_type_map": NEURONAL_TYPE_MAP,
                      "calibration_provenance": "explicit user update; existing primary and secondary statistics unchanged"})
    Path("outputs/t02_cis_estimator_audit.json").write_text(json.dumps(cis_audit, indent=2) + "\n")
    audit.update({"status": "passed", "cis_qc": cis_audit, "Lrrk2_cis_qc": gate["Lrrk2"]})
    audit.pop("stop_reason", None)
    for path in ["outputs/t02_ground_truth_audit.json", "logs/t02_ground_truth_audit.json"]:
        Path(path).write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"T02": "passed", "gate": gate, "neuronal_sensitivity": summary}, indent=2))


if __name__ == "__main__":
    main()
