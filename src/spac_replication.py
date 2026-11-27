"""CPU preparation and strict animal-blocked matching for SPAC-seq."""
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import yaml

from src.prepare_spac_seq_raw import DESTINATION, NTC

OUT = Path("outputs/spac_replication")
MANIFEST = Path("configs/experiment_manifest.yaml")
NEIGHBORS = 15
IMMUNE = {"Macrophage", "T", "Neutrophil", "DC", "B", "NK", "Mast"}


def candidate_controls(xy, centers, valid, k, lo, hi):
    if len(centers) == 0 or len(valid) < k:
        return np.empty(0, np.int32), np.empty((0, k), np.int32)
    tree = cKDTree(xy[valid])
    keep, matched = [], []
    for start in range(0, len(centers), 512):
        batch = centers[start:start + 512]
        for center, ids in zip(batch, tree.query_ball_point(xy[batch], hi, workers=2)):
            if len(ids) < k:
                continue
            controls = valid[np.asarray(ids, dtype=int)]
            square = np.square(xy[controls] - xy[center]).sum(1)
            eligible = (square >= lo**2) & (square <= hi**2)
            if eligible.sum() < k:
                continue
            controls, square = controls[eligible], square[eligible]
            keep.append(center)
            matched.append(controls[np.lexsort((controls, square))[:k]])
    return np.asarray(keep, np.int32), np.asarray(matched, np.int32).reshape(-1, k)


def neighborhood(xy, ids):
    tree = cKDTree(xy[ids])
    output = np.empty((len(ids), NEIGHBORS), dtype=np.int32)
    for start in range(0, len(ids), 16384):
        batch = ids[start:start + 16384]
        # Extra candidates resolve ties on the regular 8-um grid.
        distance, near = tree.query(xy[batch], k=32, workers=4)
        nearest = ids[near]
        assert (nearest[:, 0] == batch).all()
        order = np.lexsort((nearest, distance), axis=1)[:, 1:NEIGHBORS + 1]
        output[start:start + len(batch)] = np.take_along_axis(nearest, order, axis=1)
    return output


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    cfg = yaml.safe_load(MANIFEST.read_text())
    params = cfg["datasets"]["primary_hippocampus"]["tropism_matching"]
    assert cfg["datasets"]["secondary_spacseq"]["primary_knn"] == NEIGHBORS
    lo, hi = params["annulus_min_um"], params["annulus_max_um"]
    radius, obs_radius = params["trans_clean_niche_exclusion_um"], params["observational_split_exclusion_um"]
    count, min_neighbors = params["matches_per_cell"], params["min_clean_ring_neighbors"]
    with h5py.File(DESTINATION, "r") as handle:
        obs = ad.io.read_elem(handle["obs"])
        xy = handle["obsm/spatial"][:]
        matrix = ad.io.sparse_dataset(handle["X"])
        library = np.concatenate([np.asarray(matrix[i:i + 8192].sum(1)).ravel()
                                  for i in range(0, len(obs), 8192)])
        assert len(library) == len(obs) == len(xy) and np.isfinite(xy).all()
    mouse = obs.mouse_id.astype(str).to_numpy()
    kind = obs.cell_type.astype(str).to_numpy()
    labels = obs.guide_target.astype(str).to_numpy()
    infected = (obs.guide_umi_count.to_numpy() > 0) | obs.is_perturbed.to_numpy()
    targeting = obs.is_targeting_guide.to_numpy()
    scope = (obs.in_tissue.to_numpy() == 1) & (library > 0) & obs.guide_measurement_available.to_numpy()
    annotated = scope & obs.author_cell_type_available.to_numpy()
    candidate = annotated & ((obs.n_targeting_guides.to_numpy() == 1) | (labels == NTC))
    negative = scope & ~infected
    mice = np.unique(mouse)
    assert len(mice) == 3
    graph = np.full((len(obs), NEIGHBORS), -1, dtype=np.int32)
    controls_30, clean_80 = np.zeros(len(obs), bool), np.zeros(len(obs), bool)
    dist_guide, dist_targets = np.full(len(obs), np.inf), np.full(len(obs), np.inf)
    tables, pairs, pair_controls = [], [], []
    for mid in mice:
        raw = mouse == mid
        use = np.flatnonzero(raw & scope)
        graph[use] = neighborhood(xy, use)
        # Detected guide-positive bins constrain exclusion even when RNA or annotation failed QC.
        dist_guide[use] = cKDTree(xy[raw & infected]).query(xy[use], workers=4)[0]
        dist_targets[use] = cKDTree(xy[raw & targeting]).query(xy[use], workers=4)[0]
        ring_guide_free = negative[graph[use]].all(1)
        controls_30[use] = negative[use] & (dist_guide[use] > radius) & ring_guide_free
        clean_80[use] = ~targeting[use] & (dist_targets[use] > obs_radius)
        enough = np.zeros(len(obs), bool)
        enough[use] = negative[graph[use]].sum(1) >= min_neighbors
        section = []
        for cell_type in sorted(set(kind[raw & annotated])):
            subtype = raw & annotated & (kind == cell_type)
            allowed, matched = candidate_controls(xy, np.flatnonzero(candidate & subtype & enough),
                                                  np.flatnonzero(controls_30 & subtype), count, lo, hi)
            pairs.append(allowed)
            pair_controls.append(matched)
            section.extend(allowed.tolist())
        section = np.asarray(section, dtype=int)
        row = {"mouse_id": mid, "n_rna_bins": int(raw.sum()), "eligible_rna_bins": len(use),
               "author_annotated_eligible_bins": int((raw & annotated).sum()),
               "guide_positive_bins": int((raw & infected).sum()),
               "eligible_single_guide_centers": int((raw & candidate & targeting).sum()),
               "eligible_ntc_centers": int((raw & candidate & (labels == NTC)).sum()),
               "eligible_centers_with_5_clean_receivers": int((raw & candidate & enough).sum()),
               "strict_30um_matched_control_candidates": int((raw & controls_30 & annotated).sum()),
               "clean_80um_observational_nodes": int((raw & clean_80).sum()),
               "clean_80um_observational_edges": int((clean_80[graph[use]] & clean_80[use, None]).sum()),
               "matched_center_count": len(section), "matched_ntc_centers": int(np.count_nonzero(labels[section] == NTC))}
        tables.append(row)
        print(json.dumps(row), flush=True)
    centers, controls = np.concatenate(pairs), np.concatenate(pair_controls)
    ordering = np.argsort(centers)
    centers, controls = centers[ordering], controls[ordering]
    assert (mouse[controls] == mouse[centers, None]).all() and (kind[controls] == kind[centers, None]).all()
    assert (dist_guide[controls] > radius).all() and negative[graph[controls]].all()
    distances = np.linalg.norm(xy[centers, None] - xy[controls], axis=-1)
    assert ((distances >= lo) & (distances <= hi)).all()
    pd.DataFrame(tables).to_csv(OUT / "mouse_split_audit.csv", index=False)
    observed = pd.DataFrame({"locus": labels[centers], "mouse_id": mouse[centers]})
    by_locus = pd.crosstab(observed.locus, observed.mouse_id).reindex(columns=mice, fill_value=0)
    by_locus.to_csv(OUT / "matched_locus_counts.csv")
    np.savez(OUT / "strict_matches.npz", centers=centers, controls=controls, negative=negative,
             eligible=scope, library=library, clean_80=clean_80, graph=graph)
    report = {"status": "matched", "matched_centers": len(centers), "annulus_um": [lo, hi],
              "trans_exclusion_um": radius, "observational_exclusion_um": obs_radius,
              "matches_per_center": count, "min_case_receivers": min_neighbors,
              "processing_unit": "8-um Visium HD bin",
              "rna_eligibility": "author in_tissue == 1, positive RNA UMI total, guide measurement available",
              "matching": "same mouse and published cell type; unlabeled bins excluded as matching centers and controls",
              "guide_eligibility": "one detected targeting-guide feature, or NTC-only; all guide-positive bins excluded as receivers",
              "distinct_centers_with_matches": len(np.unique(centers))}
    (OUT / "matching_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    prepare()
