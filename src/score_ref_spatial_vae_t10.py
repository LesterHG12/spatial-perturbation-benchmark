"""Score hard zero and the supported directed T10 intervention on the frozen fold."""
import argparse
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd

from src.ceiling_data import PoolData
from src.phase2_runtime import save_json
from src.phase3_naive_cache import pooled_log2fc
from src.t05_quality import assert_training_sanity
from src.t06_score_benchmark import score_correlation
from src.t10_cis_pilot import COVERED_LOCI, METHOD
from src.train_ref_spatial_vae import MOUSE, NAME
from src.trans_pools import RECEIVER_POOLS, systema


def score(run_dir):
    outputs = Path("outputs")
    audit = json.loads((run_dir / "training_audit.json").read_text())
    assert_training_sanity(audit)
    prediction = json.loads((run_dir / "prediction_audit.json").read_text())
    assert prediction["checkpoint_run_id"] == audit["run_id"]
    assert prediction["checkpoint_epoch"] == audit["best_epoch"]
    assert prediction["all_17_targeting_loci_predicted"]
    assert prediction["heldout_mouse"] == MOUSE and prediction["model"] == NAME
    assert prediction["state_audit"]["sanity_gate_passed"]
    assert set(prediction["state_audit"]["fitted_loci"]) == COVERED_LOCI
    manifest = json.loads((outputs / "primary_evaluation_loci.json").read_text())
    approved = {row["locus"]: row for row in manifest["primary_evaluation"]}
    ceilings = pd.read_csv(outputs / "phase1_split_half_ceiling.csv").set_index("locus")
    panels = pd.read_csv(outputs / "t03_discovery_gene_panels.csv")
    baseline, directed = [], []
    with (
        h5py.File(outputs / "phase1_center_trans_profiles.h5") as source,
        h5py.File(run_dir / f"{NAME}_{MOUSE}.h5") as saved,
    ):
        genes = pd.Index(ad.io.read_elem(source["genes"]).astype(str))
        np.testing.assert_array_equal(genes, ad.io.read_elem(saved["genes"]).astype(str))
        np.testing.assert_array_equal(RECEIVER_POOLS, ad.io.read_elem(saved["receiver_pools"]).astype(str))
        loci = ad.io.read_elem(source["loci"]).astype(str)
        ntc = list(loci).index("safe_harbour_ntc")
        targets = np.flatnonzero(loci != "safe_harbour_ntc")
        assert set(loci[targets]) == set(manifest["all_loci"])
        all_centers = pd.Index(source["All/centers"][:])
        local_centers = pd.Index(saved["global_case_indices"][:])
        for pool_index, pool in enumerate(RECEIVER_POOLS):
            full = PoolData(source, pool, loci)
            observed, counts, _ = full.aggregate(np.flatnonzero(full.group_mouse == MOUSE))
            assert (counts > 0).all()
            truth = systema(observed, targets, ntc)
            keep = full.mouse == MOUSE
            positions = all_centers.get_indexer(full.centers[keep])
            local = local_centers.get_indexer(positions)
            assert (positions >= 0).all() and (local >= 0).all()
            assert (saved["receiver_counts"][pool_index, :][local] > 0).all()
            controls = full.control[keep].toarray().astype(np.float32)
            weights, labels = full.weights[keep], full.locus[keep]
            raw_naive = pooled_log2fc(saved, NAME, "hard_zero", pool_index, positions,
                                      controls, weights, labels, len(loci))
            raw_directed = pooled_log2fc(saved, NAME, METHOD, pool_index, positions,
                                         controls, weights, labels, len(loci))
            unchanged = ~np.isin(loci, list(COVERED_LOCI))
            np.testing.assert_array_equal(raw_naive[unchanged], raw_directed[unchanged])
            naive = systema(raw_naive, targets, ntc)
            update = systema(raw_directed, targets, ntc)
            for index in targets:
                locus = loci[index]
                if approved.get(locus, {}).get("receiver_pool", "All") != pool:
                    continue
                normalizer = approved.get(locus, {}).get("r_ceil_full", ceilings.loc[locus, "r_ceil_full"])
                records = panels[(panels.receiver_pool == pool) & (panels.locus == locus)]
                assert len(records)
                naive_scores, directed_scores = [], []
                for row in records.itertuples():
                    positions = genes.get_indexer(row.genes.split(";"))
                    assert (positions >= 0).all()
                    weights = np.asarray(json.loads(row.gene_weights))
                    naive_scores.append(score_correlation(truth[index, positions], naive[index, positions], weights)[0])
                    directed_scores.append(score_correlation(truth[index, positions], update[index, positions], weights)[0])
                rho, tcis_rho = float(np.mean(naive_scores)), float(np.mean(directed_scores))
                row = {
                    "model": NAME, "locus": locus, "heldout_mouse": MOUSE, "receiver_pool": pool,
                    "n_centers": int(counts[index]), "scope": "primary_high" if locus in approved else "supplementary_only",
                    "r_ceil_full": normalizer, "hard_zero_rho_de_weighted": rho, "hard_zero_eta": rho / normalizer,
                }
                baseline.append(row)
                if locus in COVERED_LOCI:
                    directed.append({**row, "tcis_rho_de_weighted": tcis_rho, "tcis_eta": tcis_rho / normalizer,
                                     "rho_gain": tcis_rho - rho, "eta_gain_percentage_points": 100 * (tcis_rho - rho) / normalizer})
    assert len(baseline) == len(manifest["all_loci"])
    assert {row["locus"] for row in directed} == COVERED_LOCI
    table = pd.DataFrame(directed)
    assert np.isfinite(table["eta_gain_percentage_points"]).all()
    pd.DataFrame(baseline).to_csv(run_dir / "refspatialvae_hard_zero_scores.csv", index=False)
    table.to_csv(run_dir / "refspatialvae_t10_scores.csv", index=False)
    save_json(run_dir / "t10_reference_result.json", {
        "status": "completed", "training_gate": audit["quality_gates"],
        "val_recon_pearson": audit["validation"]["val_recon_pearson"],
        "checkpoint_epoch": audit["best_epoch"], "heldout_mouse": MOUSE,
        "scored_directed_loci": sorted(COVERED_LOCI), "scored_hard_zero_loci": manifest["all_loci"],
        "non_estimable_directed_loci": sorted(set(manifest["all_loci"]) - COVERED_LOCI),
        "systema": "center all 17 loci with hard-zero predictions for uncovered loci",
    })
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    score(parser.parse_args().run_dir)
