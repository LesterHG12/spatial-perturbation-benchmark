"""Matched contact and paracrine ground-truth sensitivities on CPU."""
import json
from time import perf_counter

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
import yaml

from src.phase2_runtime import save_json
from src.prepare_spac_seq_raw import DESTINATION, NTC
from src.spac_ceiling import estimate
from src.spac_cis_followup import FOLLOWUP, focus_loci
from src.spac_replication import OUT


def physical_rings(xy, roots, negative, low, high):
    tree = cKDTree(xy[negative])
    near = tree.query_ball_point(xy[roots], high, workers=2)
    indices, counts = [], []
    for root, candidates in zip(roots, near):
        rows = negative[np.asarray(candidates, dtype=int)]
        squared = np.square(xy[rows] - xy[root]).sum(1)
        valid = (squared > low**2) & (squared <= high**2)
        indices.append(rows[valid])
        counts.append(int(valid.sum()))
    return operator(indices, counts, len(xy))


def operator(indices, count, n):
    count = np.asarray(count)
    indices = np.concatenate(indices)
    matrix = sparse.csr_matrix((np.repeat(1. / np.maximum(count, 1), count).astype(np.float32),
                                indices, np.r_[0, np.cumsum(count)]), shape=(len(count), n))
    return matrix, count


def multiply(matrix, source, library):
    """Stream RNA rows in contiguous blocks, sharing each read across all rings."""
    matrix = matrix.tocsr()
    required = np.unique(matrix.indices)
    values = np.zeros((matrix.shape[0], source.shape[1]), dtype=np.float32)
    for block in np.unique(required // 8192):
        lo = int(block) * 8192
        hi = min(lo + 8192, source.shape[0])
        keep = matrix[:, lo:hi]
        rows = np.unique(keep.indices)
        counts = source[lo:hi][rows].astype(np.float32)
        counts.data *= np.repeat(10000. / library[lo + rows], np.diff(counts.indptr)).astype(np.float32)
        values += (keep[:, rows] @ counts).toarray()
    return values


def run():
    start = perf_counter()
    FOLLOWUP.mkdir(exist_ok=True, parents=True)
    cfg = yaml.safe_load(open("experiment_spec.yaml", encoding="utf-8"))["phase_1_ground_truth"]
    ranges = cfg["spatial_graphs"]["biophysical_multiring_graphs"]
    loci = np.asarray([*focus_loci(), NTC])
    with np.load(OUT / "strict_matches.npz", allow_pickle=False) as saved:
        centers, controls, graph, negative, library = (
            saved[k] for k in ("centers", "controls", "graph", "negative", "library")
        )
    with np.load(OUT / "cellina_mlp_transport_profiles.npz", allow_pickle=False) as saved:
        heldout_centers = saved["matched_centers"]
    path = FOLLOWUP / "multiring_moments.h5"
    rng = np.random.default_rng(901)
    counts_audit = []
    with h5py.File(DESTINATION, "r") as source, h5py.File(path, "w") as cache:
        obs = ad.io.read_elem(source["obs"])
        genes = ad.io.read_elem(source["var"]).index.astype(str).to_numpy()
        xy = source["obsm/spatial"][:]
        labels = obs.guide_target.astype(str).to_numpy()
        mice = obs.mouse_id.astype(str).to_numpy()
        names = sorted(set(mice))
        matrix = ad.io.sparse_dataset(source["X"])
        for mouse in names:
            candidates = np.flatnonzero((mice[centers] == mouse) & np.isin(labels[centers], loci))
            if mouse == "M003":
                chosen = candidates[np.isin(centers[candidates], heldout_centers)]
            else:
                blocks = [candidates[labels[centers[candidates]] == locus] for locus in loci]
                chosen = np.sort(np.concatenate([rng.choice(ids, min(len(ids), 24 if loc == NTC else 6), replace=False)
                                                 for loc, ids in zip(loci, blocks)]))
            roots = np.unique(np.r_[centers[chosen], controls[chosen].ravel()])
            a, b = np.searchsorted(roots, centers[chosen]), np.searchsorted(roots, controls[chosen])
            n = len(a)
            valid_receiver = np.flatnonzero((mice == mouse) & negative)
            base_near = [row[negative[row]] for row in graph[roots]]
            rings = {"knn_15": operator(base_near, [len(row) for row in base_near], len(xy))}
            for name in ("juxtacrine_ring_um", "paracrine_ring_um"):
                low, high = ranges[name]
                rings[name] = physical_rings(xy, roots, valid_receiver, low, high)
            masks = {name: (count[a] >= 5) & (count[b] >= 1).all(1) for name, (_, count) in rings.items()}
            joint = np.logical_and.reduce(list(masks.values()))
            assert joint.any(), mouse
            for key, mask in masks.items():
                counts_audit.append({"mouse": mouse, "ring": key, "sampled": n,
                                     "eligible": int(mask.sum()), "used_common_support": int(joint.sum())})
            a, b = a[joint], b[joint]
            n = len(a)
            labels_at = pd.Index(loci).get_indexer(labels[centers[chosen[joint]]])
            average = sparse.csr_matrix((np.full(n * 10, .1, np.float32),
                                         (np.repeat(np.arange(n), 10), b.ravel())), shape=(n, len(roots)))
            ops = [op for ring, _ in rings.values() for op in (ring[a], average @ ring)]
            expression = multiply(sparse.vstack(ops, format="csr"), matrix, library).reshape(len(rings), 2, n, len(genes))
            for j, (key, (_, count)) in enumerate(rings.items()):
                one, other = expression[j]
                precision = 1 / (1 / count[a] + (1 / count[b]).sum(1) / 100.)
                grouping = sparse.csr_matrix((precision, (labels_at, np.arange(n))), shape=(len(loci), n))
                pieces = np.stack([grouping @ values for values in (one, other, one*one, other*other, one*other)])
                group = cache.create_group(f"{key}/{mouse}")
                group["moments"] = pieces
                group["weight"] = np.bincount(labels_at, precision, minlength=len(loci))
                group["weight_squared"] = np.bincount(labels_at, precision**2, minlength=len(loci))
                group["n"] = np.bincount(labels_at, minlength=len(loci))
            print(f"T02 multi-ring {mouse}: {n}/{len(joint)} centers with support in every graph", flush=True)
            del expression
        complete = np.logical_and.reduce([cache[f"knn_15/{mouse}/n"][:] > 0 for mouse in names])
        # Store the common locus family directly for the existing split-half estimator.
        selected_loci = loci[complete]
        assert NTC in selected_loci and len(selected_loci) > 1
        matched_counts = []
        for key in cache:
            for mouse in names:
                group = cache[key][mouse]
                for field in ("moments", "weight", "weight_squared", "n"):
                    values = group[field][:]
                    if field == "n":
                        matched_counts.extend({"graph": key, "mouse": mouse, "locus": loc, "n_centers": int(count),
                                               "split_half_estimable": bool(use)}
                                              for loc, count, use in zip(loci, values, complete))
                    del group[field]
                    group[field] = values[:, complete] if field == "moments" else values[complete]
                ad.io.write_elem(group, "loci", selected_loci.astype(str))
    tables, partitions = [], []
    with h5py.File(path, "r") as cache:
        for key in cache:
            table, partition, _ = estimate(cache[key], genes, "All")
            tables.append(table.assign(graph=key))
            partitions.append(partition.assign(graph=key))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(FOLLOWUP / "multiring_reliability.csv", index=False)
    pd.concat(partitions, ignore_index=True).to_csv(FOLLOWUP / "multiring_partitions.csv", index=False)
    pd.DataFrame(counts_audit).to_csv(FOLLOWUP / "multiring_support.csv", index=False)
    pd.DataFrame(matched_counts).to_csv(FOLLOWUP / "multiring_locus_support.csv", index=False)
    rollup = table.groupby("graph").agg(n_loci=("locus", "size"), n_high=("high", "sum"),
                                         median_split_rho=("rho_split", "median")).reset_index()
    save_json(FOLLOWUP / "multiring_audit.json", {
        "scope": "matched, capped three-mouse sample, common centers and common locus family in all three graphs",
        "sampling": "up to six centers per target and 24 NTCs per animal, before evaluating ring support",
        "ring_support": "at least five guide-negative case receivers and one guide-negative receiver for each matched control",
        "bounds": {"contact_um": ranges["juxtacrine_ring_um"], "paracrine_um": ranges["paracrine_ring_um"]},
        "results": rollup.to_dict("records"), "wall_seconds": perf_counter() - start,
    })
    print(rollup.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
