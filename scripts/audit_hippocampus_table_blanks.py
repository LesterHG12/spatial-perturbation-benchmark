"""Fill two paper-table rows using locked Hippocampus inputs read-only."""
import argparse
from pathlib import Path
from time import perf_counter

import anndata as ad
import h5py
import numpy as np
import pandas as pd

from src.ceiling_data import PoolData
from src.phase3_naive_cache import pooled_log2fc
from src.phase4_metrics import MOUSE, PROFILES, Scorer
from src.trans_pools import RECEIVER_POOLS

OUT = Path("outputs/spac_replication/gpu_indomain/mit_engaging/final_cpu_audit")


def baseline():
    scorer = Scorer()
    model = "linear_cis_shift"
    raw = {}
    with h5py.File(PROFILES, "r") as source, h5py.File(f"outputs/phase2_receiver_deltas/{model}_{MOUSE}.h5", "r") as saved:
        np.testing.assert_array_equal(scorer.genes, ad.io.read_elem(saved["genes"]).astype(str))
        np.testing.assert_array_equal(RECEIVER_POOLS, ad.io.read_elem(saved["receiver_pools"]).astype(str))
        centers = pd.Index(source["All/centers"][:])
        for i, pool in enumerate(RECEIVER_POOLS):
            data = PoolData(source, pool, scorer.loci)
            keep = data.mouse == MOUSE
            positions = centers.get_indexer(data.centers[keep])
            if (positions < 0).any():
                raise ValueError("Hippocampus center alignment changed")
            raw[pool] = pooled_log2fc(saved, model, "hard_zero", i, positions,
                                      data.control[keep].toarray().astype(np.float32),
                                      data.weights[keep], data.locus[keep], len(scorer.loci))
    scores = pd.DataFrame(scorer.score(raw, model=model, intervention="hard_zero")).query("scope == 'primary_high'")
    assert len(scores) == 12
    scores.to_csv(OUT / "hippocampus_linear_cis_shift_mouse2.csv", index=False)
    print(scores[["de_weighted_primary", "all_gene_systema_rho", "out_of_mouse_de_rho"]].mean().to_dict(), flush=True)


def jacobians():
    import torch

    from src.phase3_jacobian import cross_cell_factors
    from src.phase3_math import exact_column_mass
    from src.spac_indomain_jacobian import enrichment
    from src.t11_cpu_data import CpuT11Data
    from src.t11_models import T11Model, sha256, vanilla_source
    from src.t12_lr import REF

    start = perf_counter()
    data = CpuT11Data(MOUSE)
    archived = pd.read_csv("outputs/phase3_jacobian/cellina_mlp_edges.csv")
    edges = archived.iloc[np.linspace(0, len(archived)-1, 96, dtype=int)]
    sender, receiver = edges.sender.to_numpy(), edges.receiver.to_numpy()
    endpoints = np.r_[sender, receiver]
    assert np.isin(endpoints, data.val).all() and data.obs.guide_umi_count.iloc[endpoints].eq(0).all()
    assert (data.obs.min_dist_to_targeting_cell_um.iloc[endpoints] > 80.).all()
    assert (np.asarray(data.clean_mean.graph[receiver, sender]).ravel() > 0).all()
    path, saved = vanilla_source("refspatialvae", REF)
    np.testing.assert_array_equal(saved["full_gene_indices"], data.full_indices)
    model = T11Model(saved).base.eval().requires_grad_(False)
    with h5py.File("data/processed/phase3_input.h5", "r") as source:
        lr = source["lr_mask"][:][data.full_indices].astype(bool)
    mass = np.zeros(len(lr), dtype=np.float64)
    for rows in np.array_split(np.arange(len(sender)), 12):
        r, s = receiver[rows], sender[rows]
        local = torch.arange(len(r))
        degree = torch.from_numpy(np.diff(data.clean_mean.graph[r].indptr)).float()
        a, b = cross_cell_factors(model, data.count_features[r], data.x[s], None, None, local, local,
                                  data.library[r], data.clean_mean[r], degree)
        mass += exact_column_mass(a, b).double().sum(0).numpy()
    report = enrichment(mass, lr)
    row = dict(tissue="hippocampus_refspatialvae_followup", model="refspatialvae", n_features=len(lr),
               n_lr=int(lr.sum()), lr_mass=report.pop("lr_mass_fraction"), **report,
               n_edges=len(edges), n_output_genes=len(data.genes), checkpoint_sha256=sha256(path),
               wall_seconds=perf_counter() - start)
    pd.DataFrame([row]).to_csv(OUT / "hippocampus_refspatialvae_lr_enrichment.csv", index=False)
    print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "jacobians"))
    OUT.mkdir(parents=True, exist_ok=True)
    {"baseline": baseline, "jacobians": jacobians}[parser.parse_args().mode]()
