"""Export the frozen graph basis and clean-control contrastive pairs for T11."""
import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
from scipy.spatial import cKDTree

MOUSE = "GSM9659883"


def obs_digest(obs):
    return hashlib.sha256("\0".join(obs.index.astype(str)).encode()).hexdigest()


def choose_mates(xy, section, subtype, ligand_score, train):
    """Choose the largest ligand contrast among 32 local same-subtype candidates."""
    mate = np.full(len(section), -1, dtype=np.int32)
    for slide in np.unique(section[train]):
        slide_rows = train[section[train] == slide]
        for cell_type in np.unique(subtype[slide_rows]):
            rows = slide_rows[subtype[slide_rows] == cell_type]
            if len(rows) < 2:
                continue
            distance, index = cKDTree(xy[rows]).query(
                xy[rows], k=min(33, len(rows)), distance_upper_bound=150.000001,
            )
            safe_index = np.minimum(index, len(rows) - 1)
            other = rows[safe_index]
            eligible = (distance <= 150.) & (other != rows[:, None])
            differences = np.abs(ligand_score[other] - ligand_score[rows, None])
            differences[~eligible] = -1
            best = differences.argmax(axis=1)
            valid = differences[np.arange(len(rows)), best] > 1e-8
            mate[rows[valid]] = other[np.arange(len(rows))[valid], best[valid]]
    return mate


def prepare(destination):
    root = Path("data/processed")
    with h5py.File(root / "phase2_input.h5") as model:
        obs = ad.io.read_elem(model["obs"])
        features = model[f"fold_features/{MOUSE}"][:]
        full_features = model["full_gene_indices"][:][features]
        graph = ad.io.read_elem(model["graph"]).tocsr()
        expression = ad.io.read_elem(model["lognorm"])[:, features].tocsr()
    with h5py.File(root / "hippo_curated.h5ad") as curated:
        assert obs.index.equals(ad.io.read_elem(curated["obs"]).index)
        macro = curated["obsm/macro_basis"][:].astype(np.float32)
    with h5py.File(root / "phase3_input.h5") as phase3:
        xy = phase3["xy_um"][:]
        ligands = phase3["ligand_mask"][:][full_features]

    clean = (obs.is_clean_control & obs.analysis_eligible).to_numpy()
    mice = obs.mouse_id.astype(str).to_numpy()
    section = obs.section_id.astype(str).to_numpy()
    subtype = obs.cell_type.astype(str).to_numpy()
    train = np.flatnonzero(clean & (mice != MOUSE))
    val = np.flatnonzero(clean & (mice == MOUSE))
    assert (len(train), len(val), len(full_features)) == (96300, 77816, 3045)
    assert macro.shape == (len(obs), 32) and np.isfinite(macro).all()
    assert ligands.any()
    allowed = np.zeros(len(obs), bool)
    allowed[train] = True
    assert not obs.is_targeting_guide.to_numpy()[train].any()
    assert (obs.min_dist_to_targeting_cell_um.to_numpy()[train] > 80.).all()

    local_graph = graph[train][:, train]
    signal = np.asarray(expression[train][:, ligands].mean(axis=1)).ravel()
    degree = np.asarray(local_graph.sum(axis=1)).ravel()
    ligand_score = np.zeros(len(obs), np.float32)
    ligand_score[train] = (local_graph @ signal) / np.maximum(degree, 1)
    mate = choose_mates(xy, section, subtype, ligand_score, train[degree > 0])
    matched = train[mate[train] >= 0]
    peers = mate[matched]
    differences = np.abs(ligand_score[matched] - ligand_score[peers])
    distances = np.linalg.norm(xy[matched] - xy[peers], axis=1)
    assert len(matched) > 0 and (distances <= 150.00001).all()
    assert allowed[peers].all() and (mice[matched] == mice[peers]).all()
    assert (section[matched] == section[peers]).all() and (subtype[matched] == subtype[peers]).all()
    assert (differences > 1e-8).all()

    mean = macro[train].mean(0, dtype=np.float64)
    scale = macro[train].std(0, dtype=np.float64)
    scale[scale < 1e-8] = 1.
    macro = ((macro - mean) / scale).astype(np.float32)
    design = macro[train].astype(np.float64)
    train_types = subtype[train]
    for cell_type in np.unique(train_types):
        mask = train_types == cell_type
        design[mask] -= design[mask].mean(0)
    # Within-subtype ridge fit. The subtype intercept cancels in each pair.
    gram = design.T @ design + 1e-3 * len(train) * np.eye(design.shape[1])
    coef = np.linalg.solve(gram, (expression[train].T @ design).T).astype(np.float32)
    assert np.isfinite(coef).all()

    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination, macro=macro, macro_mean=mean, macro_scale=scale, mate=mate,
        train=train, val=val, feature_indices=full_features, residual_coef=coef,
        obs_sha256=np.asarray(obs_digest(obs)),
    )
    report = {
        "heldout_mouse": MOUSE, "n_train_cells": len(train), "n_validation_cells": len(val),
        "n_train_mates": len(matched), "n_ligand_features": int(ligands.sum()),
        "max_pair_distance_um": float(distances.max()),
        "median_neighbor_ligand_contrast": float(np.median(differences)),
        "basis": "16 graph Laplacian modes and 16 composition features, standardized on train_ctrl",
        "residual_targets": "receiver log1p expression minus train-only within-subtype macro ridge fit",
        "coordinate_use": "pair distances only; coordinates are absent from the exported packet",
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
    }
    destination.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("t11_mouse2_inputs.npz"))
    prepare(parser.parse_args().output)
