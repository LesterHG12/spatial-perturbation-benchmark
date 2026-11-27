"""Stage and apply a shared, animal-blocked evaluator for the 602-center cohort."""
import argparse
import json
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.trans_pools import PSEUDOCOUNT, systema

RUN = Path("outputs/spac_replication/gpu_indomain")


def panels(moments, weights, weight_squared, discovery, targets, ntc):
    from src.spac_ceiling import profile

    lfc, variance = profile(moments, weights, weight_squared, discovery, variance=True)
    centered = systema(lfc, targets, ntc)
    residual_variance = variance + variance[targets].sum(0) / len(targets)**2
    residual_variance[targets] -= 2 * variance[targets] / len(targets)
    expressed = moments[list(discovery), :2].sum(axis=(0, 1, 2)) > 0
    if expressed.sum() < 200:
        raise ValueError("Fewer than 200 genes detected in the specified discovery mice")
    statistic = np.abs(centered) / np.sqrt(np.maximum(residual_variance, 1e-16))
    statistic[:, ~expressed] = -np.inf
    selected = np.argsort(-statistic, kind="stable", axis=1)[:, :200]
    confidence = np.maximum(np.take_along_axis(statistic, selected, axis=1), 1e-8)
    confidence /= confidence.sum(axis=1, keepdims=True)
    return expressed, selected, confidence


def prepare():
    import anndata as ad
    import h5py
    from src.prepare_spac_seq_raw import NTC
    from src.spac_ceiling import profile
    from src.spac_cis_followup import FOLLOWUP

    with np.load(RUN / "cohort_manifest.npz", allow_pickle=False) as frame:
        centers, mice, guide, genes, columns, high = (
            frame[k] for k in ("centers", "mouse", "locus", "genes", "gene_indices", "high_loci")
        )
    with np.load(RUN / "panel_geometry.npz", allow_pickle=False) as data:
        graph, decoder, controls, negative, rows = (
            data[k] for k in ("graph", "centers", "controls", "guide_negative", "source_rows")
        )
    np.testing.assert_array_equal(rows[decoder], centers)
    case_size = negative[np.maximum(graph[decoder], 0)] & (graph[decoder] >= 0)
    ctrl_size = negative[np.maximum(graph[controls], 0)] & (graph[controls] >= 0)
    case_size, ctrl_size = case_size.sum(axis=-1), ctrl_size.sum(axis=-1)
    assert (case_size >= 5).all() and (ctrl_size >= 1).all()
    precision = 1.0 / (1.0 / case_size + (1.0 / ctrl_size).sum(1) / 100.)
    with h5py.File(FOLLOWUP / "multiring_moments.h5", "r") as source:
        cache = source["knn_15"]
        animals = sorted(cache)
        loci = ad.io.read_elem(cache[animals[0]]["loci"]).astype(str)
        targets = np.flatnonzero(loci != NTC)
        ntc = int(np.flatnonzero(loci == NTC).item())
        for mouse in animals:
            np.testing.assert_array_equal(ad.io.read_elem(cache[mouse]["loci"]).astype(str), loci)
        moments = np.stack([cache[m]["moments"][:][..., columns] for m in animals])
        weights = np.stack([cache[m]["weight"][:] for m in animals])
        squared = np.stack([cache[m]["weight_squared"][:] for m in animals])
        counts = np.stack([cache[m]["n"][:] for m in animals])
    position = pd.Index(loci).get_indexer(guide)
    assert (position >= 0).all()
    for i, mouse in enumerate(animals):
        keep = mice == mouse
        np.testing.assert_array_equal(np.bincount(position[keep], minlength=len(loci)), counts[i])
        np.testing.assert_allclose(np.bincount(position[keep], precision[keep], minlength=len(loci)), weights[i])
    truth = np.stack([systema(profile(moments, weights, squared, [i]), targets, ntc)
                      for i in range(len(animals))])
    control_mean = moments[:, 1] / weights[:, :, None]
    _, frozen_ids, frozen_weights = panels(moments, weights, squared, range(len(animals)), targets, ntc)
    discovered = [panels(moments, weights, squared, [j for j in range(len(animals)) if i != j], targets, ntc)
                  for i in range(len(animals))]
    expressed, independent_ids, _ = map(np.stack, zip(*discovered))
    ceiling = (pd.read_csv(FOLLOWUP / "multiring_reliability.csv")
               .query("graph == 'knn_15' and receiver_pool == 'All'").set_index("locus"))
    assert set(ceiling.index[ceiling.high]) == set(high)
    np.savez_compressed(RUN / "scoring_contract.npz", centers=centers, mice=mice, genes=genes, loci=loci,
                        targets=targets, ntc=ntc, positions=position, precision=precision, animals=animals,
                        high=high, counts=counts, weights=weights, truth=truth, control_mean=control_mean,
                        ceiling=ceiling.r_ceil_full.reindex(loci).to_numpy(), expressed=expressed,
                        independent_ids=independent_ids, frozen_ids=frozen_ids, frozen_weights=frozen_weights)
    audit = {"n_centers": len(centers), "n_genes": len(genes), "n_high_loci": len(high),
             "pan_guide_centering_family": loci[targets].tolist(), "primary_ring": "15-NN",
             "de_weighted_primary": "Top 200 by residual absolute Wald statistic, using all three mice. "
                                    "Continuity metric with evaluation-mouse discovery exposure.",
             "all_gene_systema_rho": "Unweighted across genes detected in the two discovery mice.",
             "out_of_mouse_de_rho": "Unweighted top 200 by residual absolute Wald statistic, "
                                    "discovered in the two other mice.",
             "discovery_by_evaluation_mouse": {m: [a for a in animals if a != m] for m in animals},
             "normalization": "DE-weighted primary rho divided by archived 15-NN sqrt(full reliability).",
             "evaluation_unit": "Metrics within each held-out mouse and scored locus.",
             "input": "NPZ centers, genes and one 2787-column prediction row per center. "
                      "Use mean absolute ring RNA or paired mean ring deltas, in linear all-RNA CP10k."}
    (RUN / "scoring_contract.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Staged {len(high)} loci across {len(animals)} animal-disjoint scoring folds.", flush=True)


def rho(prediction, truth, weight=None):
    prediction, truth = rankdata(prediction), rankdata(truth)
    if weight is None:
        weight = np.full(len(truth), 1 / len(truth))
    prediction -= prediction @ weight
    truth -= truth @ weight
    denominator = np.sqrt((prediction**2 @ weight) * (truth**2 @ weight))
    if np.ptp(truth) == 0:
        return np.nan
    if np.ptp(prediction) == 0:
        return 0.
    return float((prediction * truth) @ weight / denominator)


def score(contract, centers, genes, predictions, mode):
    if mode not in {"delta", "absolute"}:
        raise ValueError("Expected delta or absolute predictions")
    np.testing.assert_array_equal(genes, contract["genes"])
    rows = pd.Index(contract["centers"]).get_indexer(centers)
    if (rows < 0).any() or len(set(rows)) != len(rows):
        raise ValueError("Center IDs must be unique and must belong to the sealed cohort")
    if predictions.shape != (len(rows), len(genes)) or not np.isfinite(predictions).all():
        raise ValueError("Expected finite prediction vectors on the exact 2,787-gene axis")
    if mode == "absolute" and (predictions < 0).any():
        raise ValueError("Absolute prediction means must be nonnegative")
    output = []
    loci, targets, ntc = contract["loci"], contract["targets"], int(contract["ntc"])
    for i, mouse in enumerate(contract["animals"]):
        positions = contract["positions"]
        test = contract["mice"] == mouse
        provided = test[rows]
        if not provided.any():
            continue
        selected = rows[provided]
        np.testing.assert_array_equal(np.sort(selected), np.flatnonzero(test),
                                      err_msg=f"Provide the entire centering family in {mouse}")
        reference = contract["control_mean"][i]
        fold_predictions = predictions[provided]
        fold_weights = contract["precision"][selected]
        locus_rows = [positions[selected] == k for k in range(len(loci))]
        pooled = np.vstack([np.average(fold_predictions[keep], axis=0, weights=fold_weights[keep])
                            for keep in locus_rows])
        absolute = np.maximum(reference + pooled, 0.) if mode == "delta" else pooled
        predicted = systema(np.log2((absolute + PSEUDOCOUNT) / (reference + PSEUDOCOUNT)), targets, ntc)
        expressed = contract["expressed"][i]
        for k in np.flatnonzero(np.isin(loci, contract["high"])):
            p, t = predicted[k], contract["truth"][i, k]
            panel = contract["frozen_ids"][k]
            de_weighted = rho(p[panel], t[panel], contract["frozen_weights"][k])
            independent = contract["independent_ids"][i, k]
            output.append({"heldout_mouse": mouse, "locus": loci[k], "n_centers": contract["counts"][i, k],
                           "de_weighted_primary": de_weighted,
                           "all_gene_systema_rho": rho(p[expressed], t[expressed]),
                           "out_of_mouse_de_rho": rho(p[independent], t[independent]),
                           "r_ceil_full": contract["ceiling"][k],
                           "ceiling_normalized_score": de_weighted / contract["ceiling"][k]})
    if not output:
        raise ValueError("At least one complete held-out mouse is required")
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions")
    parser.add_argument("--mode", choices=("delta", "absolute"), default="delta")
    parser.add_argument("--out", default="scored_predictions.csv")
    args = parser.parse_args()
    if not args.predictions:
        prepare()
        return
    if PureWindowsPath(args.out).name != args.out or ":" in args.out or not args.out.endswith(".csv"):
        parser.error("--out must be a CSV filename inside the isolated output directory")
    with np.load(RUN / "scoring_contract.npz", allow_pickle=False) as contract:
        with np.load(args.predictions, allow_pickle=False) as data:
            result = score(contract, data["centers"], data["genes"], data["predictions"], args.mode)
    result.to_csv(RUN / args.out, index=False)


if __name__ == "__main__":
    main()
