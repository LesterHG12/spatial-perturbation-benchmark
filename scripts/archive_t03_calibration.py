"""Archive the previous calibration and freeze the observational split inputs."""
import hashlib
import json
from pathlib import Path
import shutil

import anndata as ad
import h5py
import numpy as np
import pandas as pd


def main():
    root = Path("outputs/history/t03_radius80_ash_gate_v1")
    root.mkdir(parents=True, exist_ok=True)
    sources = [Path(p) for p in ["experiment_spec.yaml", "verify_pipeline_contracts.py", "RUN_STATE.md",
               "configs/resolved_execution.json", "configs/experiment_manifest.yaml",
               "gpt_6_1_sol_autonomous_execution_protocol_and_task_prompts.md",
               "data/processed/ground_truth_trans.parquet", "data/processed/ground_truth_trans_deconvolved.parquet",
               "data/processed/ceiling_metrics.parquet", "outputs/phase1_pair_manifest.parquet",
               "outputs/phase1_section_pseudobulk.h5", "outputs/phase1_split_half_ceiling.csv",
               "outputs/phase1_contract_result.json", "outputs/pipeline_status.json",
               "outputs/fig1a_split_half_ceiling.pdf", "outputs/fig1a_split_half_ceiling.png"]]
    sources += list(Path("outputs").glob("t02_*.json")) + list(Path("outputs").glob("t03_*"))
    sources += [Path(p) for p in ["src/t02_ground_truth.py", "src/t03_split_half_ceiling.py", "src/reliability.py",
                "scripts/record_phase1_result.py", "scripts/finalize_t03_ash.py"]]
    for path in sources:
        target = root / path
        if path.is_file() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    lock = Path("outputs/t03_observational_split_lock.json")
    if not lock.exists():
        immutable = [Path(p) for p in ["data/processed/hippo_curated.h5ad", "outputs/phase1_cell_split_manifest.parquet",
                     "outputs/phase1_split_summary.json", "outputs/phase2_split_audit.json", "outputs/t01_graph_audit.json"]]
        immutable += list(Path("outputs/denoisers").glob("*.npz"))
        digests = {}
        for path in immutable:
            with path.open("rb") as stream:
                digests[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
            print("Frozen:", path, flush=True)
        lock.write_text(json.dumps({"scope": "T01 curated object, split memberships, audits and all fitted denoisers must remain byte-identical", "sha256": digests}, indent=2) + "\n")
    with h5py.File("data/processed/hippo_curated.h5ad", "r") as handle:
        obs = ad.io.read_elem(handle["obs"])
        xy = handle["obsm/spatial"][:]
        guides = ad.io.read_elem(handle["obsm/guide_counts"])
        loci = ad.io.read_elem(handle["uns/guide_loci"]).astype(str)
    targeting = np.asarray((guides[:, loci != "safe_harbour_ntc"] > 0).sum(axis=1)).ravel()
    rows = []
    for j, locus in enumerate(loci):
        active = guides[:, j].toarray().ravel() > 0
        mask = active & (targeting == (0 if locus == "safe_harbour_ntc" else 1)) & obs.analysis_eligible.to_numpy()
        for mouse in sorted(obs.mouse_id.unique()):
            rows.append({"locus": str(locus), "mouse_id": str(mouse), "single_target_centers": int((mask & (obs.mouse_id == mouse).to_numpy()).sum())})
    counts = pd.DataFrame(rows)
    counts.to_csv("outputs/t03_single_target_counts_by_mouse.csv", index=False)
    print(counts.pivot(index="locus", columns="mouse_id", values="single_target_centers").to_string(), flush=True)
    m2 = (obs.mouse_id == "GSM9659883").to_numpy()
    print("Mouse2 coordinate range um:", xy[m2].min(axis=0), xy[m2].max(axis=0), flush=True)
    print("Mouse2 anatomical labels:", obs.loc[m2, "anatomical_region"].value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()
