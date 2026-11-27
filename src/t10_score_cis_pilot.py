"""Score covered T10 pilot loci with the frozen Mouse 2 benchmark inputs."""

import argparse
import json
from pathlib import Path
import sys

import anndata as ad
import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ceiling_data import PoolData
from src.phase3_naive_cache import pooled_log2fc
from src.t06_score_benchmark import score_correlation
from src.t10_cis_pilot import COVERED_LOCI, METHOD
from src.trans_pools import RECEIVER_POOLS, systema

MOUSE = "GSM9659883"
MODEL_VARIANTS = {
    "cellina_mlp": ("cellina_mlp",),
    "cellina_gat": ("cellina_gat",),
    "spatialprop": ("spatialprop_raw", "spatialprop_tempered"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_VARIANTS, required=True)
    args = parser.parse_args()
    out = ROOT / "outputs"
    manifest = json.loads((out / "primary_evaluation_loci.json").read_text())
    approved = {row["locus"]: row for row in manifest["primary_evaluation"]}
    ceilings = pd.read_csv(out / "phase1_split_half_ceiling.csv").set_index("locus")
    panels = pd.read_csv(out / "t03_discovery_gene_panels.csv")
    prediction_path = out / "t10_pilot_receiver_deltas" / f"{args.model}_{MOUSE}.h5"
    records = []
    with (
        h5py.File(out / "phase1_center_trans_profiles.h5") as source,
        h5py.File(out / "phase3_naive_mouse2_reference.h5") as reference,
        h5py.File(prediction_path) as prediction,
    ):
        genes = pd.Index(ad.io.read_elem(source["genes"]).astype(str))
        loci = ad.io.read_elem(source["loci"]).astype(str)
        np.testing.assert_array_equal(loci, ad.io.read_elem(reference["loci"]).astype(str))
        np.testing.assert_array_equal(genes, ad.io.read_elem(reference["genes"]).astype(str))
        np.testing.assert_array_equal(genes, ad.io.read_elem(prediction["genes"]).astype(str))
        locus_index = pd.Index(loci)
        ntc = locus_index.get_loc("safe_harbour_ntc")
        targets = np.flatnonzero(loci != "safe_harbour_ntc")
        all_centers = pd.Index(source["All/centers"][:])
        for pool_id, pool in enumerate(RECEIVER_POOLS):
            full = PoolData(source, pool, loci)
            observed, counts, _ = full.aggregate(np.flatnonzero(full.group_mouse == MOUSE))
            assert (counts > 0).all()
            truth = systema(observed, targets, ntc)
            for model in MODEL_VARIANTS[args.model]:
                naive = reference[f"{pool}/{model}"][:]
                updated = naive.copy()
                for locus in sorted(COVERED_LOCI):
                    position = locus_index.get_loc(locus)
                    keep = (full.mouse == MOUSE) & (full.locus == position)
                    case_positions = all_centers.get_indexer(full.centers[keep])
                    assert keep.sum() == counts[position] and (case_positions >= 0).all()
                    updated[position] = pooled_log2fc(
                        prediction, model, METHOD, pool_id, case_positions,
                        full.control[keep].toarray().astype(np.float32),
                        full.weights[keep], np.zeros(keep.sum(), dtype=int), 1,
                    )[0]
                naive_centered = systema(naive, targets, ntc)
                updated_centered = systema(updated, targets, ntc)
                for locus in sorted(COVERED_LOCI):
                    selected_pool = approved.get(locus, {}).get("receiver_pool", "All")
                    if selected_pool != pool:
                        continue
                    position = locus_index.get_loc(locus)
                    normalizer = approved.get(locus, {}).get("r_ceil_full", ceilings.loc[locus, "r_ceil_full"])
                    relevant = panels[(panels.receiver_pool == pool) & (panels.locus == locus)]
                    baseline, pilot = [], []
                    for panel in relevant.itertuples():
                        gene_index = genes.get_indexer(panel.genes.split(";"))
                        assert (gene_index >= 0).all()
                        weights = np.asarray(json.loads(panel.gene_weights))
                        baseline.append(score_correlation(truth[position, gene_index], naive_centered[position, gene_index], weights)[0])
                        pilot.append(score_correlation(truth[position, gene_index], updated_centered[position, gene_index], weights)[0])
                    assert baseline
                    baseline_rho, pilot_rho = float(np.mean(baseline)), float(np.mean(pilot))
                    records.append({
                        "model": model, "locus": locus, "heldout_mouse": MOUSE, "receiver_pool": pool,
                        "n_centers": int(counts[position]), "scope": "primary_high" if locus in approved else "supplementary_only",
                        "hard_zero_rho_de_weighted": baseline_rho, "tcis_rho_de_weighted": pilot_rho,
                        "rho_gain": pilot_rho - baseline_rho, "r_ceil_full": normalizer,
                        "hard_zero_eta": baseline_rho / normalizer if normalizer > 0 else np.nan,
                        "tcis_eta": pilot_rho / normalizer if normalizer > 0 else np.nan,
                        "eta_gain_percentage_points": 100 * (pilot_rho - baseline_rho) / normalizer if normalizer > 0 else np.nan,
                    })
    table = pd.DataFrame(records)
    assert len(table) == 2 * len(MODEL_VARIANTS[args.model])
    table.to_csv(out / f"t10_pilot_{args.model}_spatial_scores.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
