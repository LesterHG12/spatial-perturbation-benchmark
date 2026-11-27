"""Fit the prespecified observational score without edited-cell RNA."""
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd

from src.phase4_metrics import MANIFEST, OUT
from src.prepare_t11_inputs import MOUSE


def run():
    loci = json.loads(MANIFEST.read_text())["all_loci"]
    with h5py.File("data/processed/phase2_input.h5", "r") as f:
        obs = ad.io.read_elem(f["obs"])
        all_genes = ad.io.read_elem(f["genes_all"]).astype(str)
        union = f["full_gene_indices"][:]
        fold = f[f"fold_features/{MOUSE}"][:]
        eligible = (obs.is_clean_control & obs.analysis_eligible).to_numpy()
        mice = obs.mouse_id.astype(str).to_numpy()
        train = np.flatnonzero(eligible & (mice != MOUSE))
        assert len(train) == 96300
        assert not obs.is_targeting_guide.to_numpy()[train].any()
        assert set(mice[train]) == {"GSM8449354", "GSM9659884"}
        assert obs.min_dist_to_targeting_cell_um.to_numpy()[train].min() > 80
        x = ad.io.read_elem(f["lognorm"])[train][:, fold].tocsr()
    gene = pd.Index(all_genes[union[fold]])
    source = gene.get_indexer(loci)
    assert (source >= 0).all()
    with h5py.File("data/processed/phase3_input.h5", "r") as f:
        ligand = np.flatnonzero(f["ligand_mask"][:][union[fold]])
    types = obs.cell_type.astype(str).to_numpy()[train]
    variance = np.zeros(len(source))
    covariance = np.zeros((len(source), len(ligand)))
    for subtype in np.unique(types):
        block = x[types == subtype]
        a = block[:, source].astype(np.float64)
        b = block[:, ligand].astype(np.float64)
        sum_a, sum_b = np.asarray(a.sum(0)).ravel(), np.asarray(b.sum(0)).ravel()
        variance += np.asarray(a.multiply(a).sum(0)).ravel() - sum_a**2 / len(types[types == subtype])
        covariance += (a.T @ b).toarray() - np.outer(sum_a, sum_b) / block.shape[0]
    variance /= len(train)
    covariance /= len(train)
    keep = source[:, None] != ligand[None, :]
    rms_cov = np.sqrt((np.square(covariance) * keep).sum(1) / keep.sum(1))
    directed = np.isin(loci, ["Srf", "Olig2"])
    result = pd.DataFrame({
        "locus": loci, "n_train_ctrl": len(train), "n_nonself_ligands": keep.sum(1),
        "wt_within_subtype_variance": variance, "rms_covariance_with_ligands": rms_cov,
        "has_directed_regulon": directed, "I_g": variance * rms_cov,
        "I_g_regulon_sensitivity": variance * rms_cov * (1 + directed),
    })
    result.to_csv("outputs/phase4_identifiability_score.csv", index=False)
    result.to_parquet("results/identifiability_scores.parquet", index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
