"""Re-score Engaging predictions and run the SPAC-seq Oracle and spectral diagnostics."""
import argparse
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from scripts.stage_spac_gpu_scoring import score
from src.center_spectral_null import center_null
from src.spac_ceiling import extract_rows
from src.spac_spectral_followup import diagnostic


MODELS = ("cellina_mlp", "cellina_gat", "refspatialvae")
MICE = ("M001", "M002", "M003")
OBS_ARMS = ("hard_zero", "oracle_full", "oracle_secretome")
CONCERT_ARM = "supervised_seen_perturbation_unseen_mouse"
METRICS = ("de_weighted_primary", "all_gene_systema_rho", "out_of_mouse_de_rho",
           "ceiling_normalized_score")
ROOT = Path("outputs/spac_replication/gpu_indomain")


def observed_ring_shifts(panel_path, neighbors, eligible, centers, controls):
    all_roots = np.r_[centers, controls.ravel()]
    near = neighbors[all_roots]
    keep = (near >= 0) & eligible[np.maximum(near, 0)]
    counts = keep.sum(axis=1)
    if np.any(counts[:len(centers)] < 5) or np.any(counts[len(centers):] < 1):
        raise ValueError("Measured rings do not satisfy the sealed receiver counts")
    receiver_rows, inverse = np.unique(near[keep], return_inverse=True)
    pairs = sparse.csr_matrix(
        (np.repeat(1. / counts, counts), inverse, np.r_[0, counts.cumsum()]),
        shape=(len(all_roots), len(receiver_rows)),
    )
    with h5py.File(panel_path, "r") as panel:
        obs = ad.io.read_elem(panel["obs"])
        full_library = obs.full_library.to_numpy(dtype=np.float32)
        counts_matrix = ad.io.sparse_dataset(panel["X"])
        linear = extract_rows(counts_matrix, receiver_rows, full_library)
        order = np.argsort(centers)
        xy = panel["obsm/spatial"][centers[order]][np.argsort(order)]
    mean = (pairs @ linear).toarray()
    case, control = np.split(mean, [len(centers)])
    return case - control.reshape(len(centers), controls.shape[1], -1).mean(axis=1), xy


def load_run(folder, model, mouse, exact_centers, genes):
    is_concert = model == "concert"
    keys = ("predictions",) if is_concert else OBS_ARMS
    with np.load(folder / "ring_predictions.npz", allow_pickle=False) as bundle:
        np.testing.assert_array_equal(bundle["genes"], genes)
        np.testing.assert_array_equal(np.sort(bundle["centers"]), np.sort(exact_centers))
        order = pd.Index(bundle["centers"]).get_indexer(exact_centers)
        profiles = {name: bundle[name][order] for name in keys}
    if is_concert:
        profiles = {CONCERT_ARM: profiles["predictions"]}
    for name, values in profiles.items():
        if values.shape != (len(exact_centers), len(genes)) or not np.isfinite(values).all():
            raise ValueError(f"Malformed predictions for {mouse}/{model}/{name}")
    return profiles


def macro_tables(responses, xy, labels, model, mouse):
    pooled = pd.DataFrame(diagnostic(responses, xy, labels))
    records = []
    for locus in np.unique(labels):
        at = labels == locus
        n = int(at.sum())
        for arm, profile in responses.items():
            primary = center_null(profile[at], xy[at])
            records.append({"locus": locus, "intervention": arm, "basis": "full", **primary})
            if n >= 3:
                rank_cap = min(4, (n - 1) // 2)
                capped = center_null(profile[at], xy[at], cap=rank_cap)
                records.append({"locus": locus, "intervention": arm, "basis": "rank_capped", **capped})
    return (pooled.assign(model=model, heldout_mouse=mouse),
            pd.DataFrame(records).assign(model=model, heldout_mouse=mouse))


def oracle_gains(table, strata):
    baseline = table[table.intervention == "hard_zero"].set_index(["heldout_mouse", "model", "locus"])
    arms = table[table.intervention.str.startswith("oracle")].copy()
    for metric in METRICS:
        arms[f"{metric}_gain"] = arms[metric] - baseline[metric].reindex(
            pd.MultiIndex.from_frame(arms[["heldout_mouse", "model", "locus"]])).to_numpy()
    arms["ceiling_gain_percentage_points"] = 100. * arms["ceiling_normalized_score_gain"]
    arms = arms.merge(strata, on="locus", validate="many_to_one")
    arms["target_class"] = np.select(
        [arms.direct_surface_or_ligand, arms.strict_intracellular],
        ["direct_surface_or_ligand", "strict_intracellular"], default="other_or_unknown",
    )
    return arms


def analyze(observational, concert, out, input_dir):
    if observational is None and concert is None:
        raise ValueError("Supply at least one Engaging results directory")
    with np.load(input_dir / "cohort_manifest.npz", allow_pickle=False) as manifest:
        centers, genes, labels, mice, high = (manifest[name] for name in
                                              ("centers", "genes", "locus", "mouse", "high_scored"))
    with np.load(input_dir / "panel_geometry.npz", allow_pickle=False) as geometry:
        neighbors, eligible = geometry["graph"], geometry["guide_negative"]
        root, controls = geometry["centers"], geometry["controls"]
        np.testing.assert_array_equal(geometry["source_rows"][root], centers)
    scopes = []
    if observational is not None:
        scopes.extend((observational, "M003", model) for model in MODELS)
    if concert is not None:
        scopes.extend((concert, mouse, "concert") for mouse in MICE)

    scores, pooled, per_locus = [], [], []
    with np.load(input_dir / "scoring_contract.npz", allow_pickle=False) as contract:
        for root_dir, mouse, model in scopes:
            select = mice == mouse
            folder = root_dir / mouse / model
            profiles = load_run(folder, model, mouse, centers[select], genes)
            for arm, delta in profiles.items():
                scores.append(score(contract, centers[select], genes, delta, "delta").assign(
                    model=model, intervention=arm))
            if model != "concert":
                use = select & high
                if model == MODELS[0]:
                    observed, xy = observed_ring_shifts(input_dir / "panel_input.h5ad", neighbors,
                                                        eligible, root[use], controls[use])
                    summary, by_locus = macro_tables({"observed": observed}, xy, labels[use],
                                                      "observed", mouse)
                    pooled.append(summary)
                    per_locus.append(by_locus)
                summary, by_locus = macro_tables({k: v[high[select]] for k, v in profiles.items()},
                                                  xy, labels[use], model, mouse)
                pooled.append(summary)
                per_locus.append(by_locus)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.concat(scores, ignore_index=True)
    table.to_csv(out / "indomain_benchmark.csv", index=False)
    table.groupby(["heldout_mouse", "model", "intervention"], as_index=False)[list(METRICS)].mean().to_csv(
        out / "indomain_summary.csv", index=False)
    if observational is not None:
        strata = pd.read_csv(input_dir / "target_strata.csv")
        changes = oracle_gains(table, strata)
        changes.to_csv(out / "t07_oracle_per_locus.csv", index=False)
        groups = ["model", "intervention", "target_tested", "target_class"]
        changes.groupby(groups, as_index=False).agg(
            n_loci=("locus", "size"), de_weighted_gain=("de_weighted_primary_gain", "mean"),
            all_gene_gain=("all_gene_systema_rho_gain", "mean"),
            independent_de_gain=("out_of_mouse_de_rho_gain", "mean"),
            ceiling_gain_pp=("ceiling_gain_percentage_points", "mean"),
        ).to_csv(out / "t07_oracle_strata.csv", index=False)
        pd.concat(pooled, ignore_index=True).to_csv(out / "t08_macro_pooled.csv", index=False)
        pd.concat(per_locus, ignore_index=True).to_csv(out / "t08_macro_per_locus.csv", index=False)
    print(f"Saved {len(table)} locus/model/intervention scores to {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observational", type=Path, help="Path to spac-indomain/results/training")
    parser.add_argument("--concert", type=Path, help="Path to spac-concert/results/training")
    parser.add_argument("--input-dir", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "mit_engaging" / "analysis")
    args = parser.parse_args()
    analyze(args.observational, args.concert, args.out, args.input_dir)


if __name__ == "__main__":
    main()
