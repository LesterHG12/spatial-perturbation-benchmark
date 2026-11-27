"""Project measured Mouse 2 receiver shifts onto the frozen T08 basis on CPU."""

import argparse
import json
from pathlib import Path
import sys

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.phase3_math import fractions_from_coefficients

MOUSE = "GSM9659883"


def sparse_rows(dataset, indices):
    """Read each unique row once and preserve the receiver-instance order."""
    unique, inverse = np.unique(indices, return_inverse=True)
    return dataset[unique, :].toarray().astype(np.float32, copy=False)[inverse]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    out = ROOT / "outputs"
    processed = ROOT / "data/processed"
    with np.load(processed / "phase2_graphs/evaluation.npz") as pack:
        centers, case, receivers = (pack[key] for key in ("centers", "case_index", "roots"))

    rows = []
    with (
        h5py.File(processed / "phase2_input.h5", "r") as expression,
        h5py.File(processed / "phase3_input.h5", "r") as basis,
        h5py.File(out / "phase1_center_trans_profiles.h5", "r") as profiles,
        threadpool_limits(limits=4, user_api="blas"),
    ):
        obs = ad.io.read_elem(expression["obs"])
        genes = ad.io.read_elem(expression["genes_all"]).astype(str)
        np.testing.assert_array_equal(genes, ad.io.read_elem(profiles["genes"]).astype(str))
        scaled_library = obs["phase2_full_library"].to_numpy(dtype=np.float32)
        mouse = obs["mouse_id"].astype(str).to_numpy()
        counts = ad.io.sparse_dataset(expression["counts_all"])
        pool_lookup = {}
        for pool in ("All", "Neuronal", "Glial"):
            local = profiles[pool]
            pool_lookup[pool] = (pd.Index(local["centers"][:]).get_indexer(centers), ad.io.sparse_dataset(local["control_linear"]))

        for locus, group in basis["spectral"].items():
            instances = group["rows"][:]
            pool = group.attrs["receiver_pool"]
            lookup, controls = pool_lookup[pool]
            receiver_ids = receivers[instances]
            control_rows = lookup[case[instances]]
            assert (control_rows >= 0).all()
            assert (mouse[centers[case[instances]]] == MOUSE).all()
            assert (mouse[receiver_ids] == MOUSE).all()
            library = scaled_library[receiver_ids]
            assert np.isfinite(library).all() and (library > 0).all()
            q, region_q = group["q"][:], group["region_q"][:]
            coefficient = np.zeros((q.shape[1], len(genes)), dtype=np.float64)
            region_coefficient = np.zeros((region_q.shape[1], len(genes)), dtype=np.float64)
            energy = 0.0
            for start in range(0, len(instances), args.batch_size):
                batch = slice(start, start + args.batch_size)
                observed = sparse_rows(counts, receiver_ids[batch])
                observed /= library[batch, None]
                observed *= np.float32(10000)
                delta = (observed - sparse_rows(controls, control_rows[batch])).astype(np.float64)
                coefficient += q[batch].T @ delta
                region_coefficient += region_q[batch].T @ delta
                energy += np.einsum("ij,ij->", delta, delta)
            fractions = fractions_from_coefficients(energy, coefficient, region_coefficient, json.loads(group.attrs["ranges"]))
            rows.append({
                "model": "observed_trans", "intervention": "observed", "locus": locus,
                "receiver_pool": pool, "n_receiver_instances": len(instances),
                "n_output_genes": len(genes), **fractions,
            })
            print(f"{locus}: {len(instances)} receiver instances, macro fraction {fractions['macro_energy_fraction']:.4f}", flush=True)

    observed_table = pd.DataFrame(rows)
    manifest = json.loads((out / "primary_evaluation_loci.json").read_text())
    assert set(observed_table.locus) == set(manifest["all_loci"])
    expected_pool = {row["locus"]: row["receiver_pool"] for row in manifest["primary_evaluation"]}
    assert all(expected_pool.get(row.locus, "All") == row.receiver_pool for row in observed_table.itertuples())
    spectra = out / "phase3_spectral_raw"
    tables = [pd.read_csv(spectra / f"{model}_{MOUSE}.csv") for model in ("cellina_mlp", "cellina_gat", "spatialprop")]
    combined = pd.concat([*tables, observed_table], ignore_index=True)
    combined["evaluation_scope"] = np.where(combined.locus.isin(expected_pool), "primary_high", "supplementary_only")
    combined["projection_device"] = np.where(combined.model.eq("observed_trans"), "cpu", "cuda_cached")
    combined.to_csv(out / "phase3_spectral_collapse_local.csv", index=False)
    observed_table.to_csv(spectra / f"observed_{MOUSE}_cpu.csv", index=False)
    print("Saved paired model and empirical T08 spectra for all loci.", flush=True)


if __name__ == "__main__":
    main()
