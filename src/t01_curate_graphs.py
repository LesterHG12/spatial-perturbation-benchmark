"""CPU T01: animal-blocked clean niches, graphs, invariant macro-basis, and train-only denoising."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONHASHSEED"] = "42"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
import gc
import json
from pathlib import Path
import random
import shutil
import time
import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.linalg import eigsh
from scipy.sparse.csgraph import connected_components
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
import torch
import yaml

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.backends.cudnn.deterministic = True
threadpool_limits(4)

TYPES = ["CA1_Pyr", "CA3_Pyr", "DG_Granule", "Astrocyte", "Microglia", "Oligo", "OPC", "Interneuron", "Endothelial", "Cortical_Pyr", "Subiculum_Pyr", "VLMC", "Pericyte", "SMC", "Other", "Unresolved"]


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def append_csr_group(handle, name, shape, blocks):
    group = handle.create_group(name)
    group.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0", "shape": shape})
    data = group.create_dataset("data", shape=(0,), maxshape=(None,), dtype="float32", compression="gzip")
    indices = group.create_dataset("indices", shape=(0,), maxshape=(None,), dtype="int32", compression="gzip")
    indptr = np.zeros(shape[0] + 1, dtype=np.int64)
    row, nnz = 0, 0
    for block in blocks:
        block = block.tocsr().astype(np.float32)
        block.eliminate_zeros()
        block.sum_duplicates()
        block.sort_indices()
        end = nnz + block.nnz
        data.resize((end,))
        indices.resize((end,))
        data[nnz:end], indices[nnz:end] = block.data, block.indices
        indptr[row + 1:row + block.shape[0] + 1] = block.indptr[1:] + nnz
        row += block.shape[0]
        nnz = end
    assert row == shape[0]
    group.create_dataset("indptr", data=indptr, compression="gzip")


def clean_split(obs, xy, guides, loci, spec):
    safe = np.asarray(loci).astype(str) == "safe_harbour_ntc"
    targeting = np.asarray(guides[:, ~safe].sum(axis=1)).ravel() > 0
    distances = np.full(len(obs), np.inf, dtype=np.float32)
    for section in sorted(obs.section_id.unique()):
        rows = np.flatnonzero((obs.section_id == section).to_numpy())
        centers = rows[targeting[rows]]
        if len(centers):
            distances[rows] = cKDTree(xy[centers]).query(xy[rows], k=1, workers=4)[0].astype(np.float32)
    clean = (~targeting) & (distances > 80.0) & obs.analysis_eligible.to_numpy()
    obs["is_targeting_guide"] = targeting
    obs["min_dist_to_targeting_cell_um"] = distances
    obs["is_clean_control"] = clean
    cfg = spec["phase_2_observational_benchmark"]["splits"]
    train_mice = cfg["train_mice"]
    held_out = cfg["primary_test_mouse"]
    splits = np.full(len(obs), "excluded", dtype=object)
    splits[clean & obs.mouse_id.isin(train_mice).to_numpy()] = "train_ctrl"
    splits[clean & (obs.mouse_id == held_out).to_numpy()] = "val_ctrl"
    # All held-out non-clean guide-negative receiver cells remain available for counterfactual evaluation.
    splits[(obs.mouse_id == held_out).to_numpy() & ~targeting & ~clean] = "test_receiver"
    splits[(obs.mouse_id == held_out).to_numpy() & targeting] = cfg["test_center_split_label"]
    obs["split"] = pd.Categorical(splits)
    assert not (targeting & (splits == "train_ctrl")).any()
    assert set(obs.loc[splits == "train_ctrl", "mouse_id"]).isdisjoint(set(obs.loc[splits == "test_pert", "mouse_id"]))
    assert (distances[splits == "train_ctrl"] > 80).all()
    summary = []
    for section, frame in obs.groupby("section_id", observed=True):
        summary.append({"section_id": str(section), "mouse_id": str(frame.mouse_id.iloc[0]), "n_cells": len(frame),
                        "n_targeting_guide_cells": int(frame.is_targeting_guide.sum()), "n_clean_control": int(frame.is_clean_control.sum()),
                        "split_counts": frame["split"].value_counts().to_dict()})
    write_json("outputs/phase1_split_summary.json", {"status": "splits_assigned", "strategy": cfg["strategy"], "sections": summary})
    return obs


def build_graphs(obs, xy):
    n = len(obs)
    graph_rows, graph_cols, graph_distances = [], [], []
    pairs80, contact15, contact25, para25, para15 = [], [], [], [], []
    macro = np.zeros((n, 32), dtype=np.float32)
    spectral_audit = []
    for section in sorted(obs.section_id.unique()):
        rows = np.flatnonzero((obs.section_id == section).to_numpy())
        coordinates = xy[rows]
        tree = cKDTree(coordinates)
        distances, neighbors = tree.query(coordinates, k=17, workers=4)
        # Remove self explicitly; duplicate coordinates cannot cause accidental self-loops.
        keep = neighbors != np.arange(len(rows))[:, None]
        neighbors = np.array([v[k][:15] for v, k in zip(neighbors, keep)], dtype=np.int32)
        distances = np.linalg.norm(coordinates[:, None, :] - coordinates[neighbors], axis=2)
        local_rows = np.repeat(np.arange(len(rows)), 15)
        graph_rows.append(rows[local_rows])
        graph_cols.append(rows[neighbors.ravel()])
        graph_distances.append(distances.ravel().astype(np.float32))
        pairs = tree.query_pairs(80.0, output_type="ndarray")
        pdist = np.linalg.norm(coordinates[pairs[:, 0]] - coordinates[pairs[:, 1]], axis=1)
        for output, mask in [(contact15, pdist <= 15), (contact25, pdist <= 25),
                             (para25, pdist > 25), (para15, pdist > 15)]:
            chosen = pairs[mask]
            output.append((rows[chosen[:, 0]], rows[chosen[:, 1]]))
        del pairs, pdist
        types = obs.cell_type.iloc[rows].astype(str).to_numpy()
        type_codes = pd.Index(TYPES).get_indexer(types)
        assert (type_codes >= 0).all(), "Unknown type must be explicitly added to composition vocabulary"
        # Composition is a function of labels and physical distances, not raw coordinate features.
        composition = np.zeros((len(rows), 16), dtype=np.float32)
        for first in range(0, len(rows), 1024):
            hood = tree.query_ball_point(coordinates[first:first + 1024], 150.0, workers=4)
            for offset, members in enumerate(hood):
                codes = type_codes[members]
                composition[first + offset] = np.bincount(codes, minlength=16) / len(codes)
        weights = np.exp(-(distances.ravel() ** 2) / (2 * 100.0**2)).astype(np.float64)
        adjacency = sparse.csr_matrix((weights, (local_rows, neighbors.ravel())), shape=(len(rows), len(rows)))
        adjacency = adjacency.maximum(adjacency.T)
        degree = np.asarray(adjacency.sum(axis=1)).ravel()
        invroot = 1.0 / np.sqrt(np.maximum(degree, 1e-12))
        normalized = adjacency.multiply(invroot[:, None]).multiply(invroot[None, :]).tocsr()
        laplacian = sparse.eye(len(rows), format="csr") - normalized
        print(f"Spectral macro-basis for {section}: {len(rows):,} nodes", flush=True)
        n_components = connected_components(adjacency, directed=False, return_labels=False)
        eigenvalues, eigenvectors = eigsh(laplacian, k=16 + n_components, sigma=-0.001, which="LM", tol=1e-5,
                                          v0=np.random.default_rng(42).normal(size=len(rows)))
        order = np.argsort(eigenvalues)
        nontrivial = order[eigenvalues[order] > 1e-9][:16]
        assert len(nontrivial) == 16, "Need 16 non-trivial spatial modes after removing ALL disconnected-component null modes"
        basis = eigenvectors[:, nontrivial]
        # Resolve sign indeterminacy using intrinsic cell IDs; align the low-frequency
        # subspace to shared composition anchors (no raw-slide coordinates).
        for j in range(16):
            if basis[np.argmax(np.abs(basis[:, j])), j] < 0:
                basis[:, j] *= -1
        anchors = composition - composition.mean(axis=0)
        left, _, right = np.linalg.svd(basis.T @ anchors, full_matrices=False)
        basis = basis @ (left @ right)
        assert np.allclose(basis.T @ basis, np.eye(16), atol=1e-4)
        macro[rows, :16] = basis.astype(np.float32)
        macro[rows, 16:] = composition
        spectral_audit.append({"section_id": str(section), "computed_eigenvalues": eigenvalues[order].tolist(),
                               "n_spatial_components": int(n_components), "nontrivial_eigenvalues": eigenvalues[nontrivial].tolist(),
                               "alignment": "composition-anchored orthogonal Procrustes after deterministic sign orientation"})
        del adjacency, normalized, laplacian, eigenvectors, basis, composition
        gc.collect()
    row = np.concatenate(graph_rows)
    col = np.concatenate(graph_cols)
    distance = np.concatenate(graph_distances)
    knn = sparse.csr_matrix((np.ones(len(row), dtype=np.uint8), (row, col)), shape=(n, n))
    assert knn.nnz == n * 15 and not knn.diagonal().any()
    def radius_graph(chunks):
        r = np.concatenate([v[0] for v in chunks])
        c = np.concatenate([v[1] for v in chunks])
        return sparse.csr_matrix((np.ones(2 * len(r), dtype=np.uint8), (np.concatenate([r, c]), np.concatenate([c, r]))), shape=(n, n))
    graphs = {"knn_15": knn, "knn_15_distances": sparse.csr_matrix((distance, (row, col)), shape=(n, n)),
              "adj_contact_15um": radius_graph(contact15), "adj_contact_25um": radius_graph(contact25),
              "adj_paracrine_80um": radius_graph(para25), "adj_paracrine_15_80um": radius_graph(para15)}
    return graphs, macro, spectral_audit


def normalized_blocks(a):
    source = a.X  # Cache the backed sparse dataset once, avoiding repeated indptr decoding.
    for first in range(0, a.n_obs, 2048):
        block = source[first:first + 2048].tocsr().astype(np.float32)
        sums = np.asarray(block.sum(axis=1)).ravel()
        block.data *= np.repeat(1e4 / np.maximum(sums, 1), np.diff(block.indptr))
        np.log1p(block.data, out=block.data)
        yield block


def denoising_fold(handle, obs, held_out, fold_name, panel_size=2000):
    group = handle["X"]
    dataset = ad.io.sparse_dataset(group)
    training = obs.is_clean_control.to_numpy() & (obs.mouse_id != held_out).to_numpy()
    train_rows = np.flatnonzero(training)
    assert len(train_rows) > 16
    assert not obs.is_targeting_guide.to_numpy()[train_rows].any()
    assert (obs.min_dist_to_targeting_cell_um.to_numpy()[train_rows] > 80).all()
    print(f"Denoising {fold_name}: fit only {len(train_rows):,} clean nodes, held out {held_out}", flush=True)
    train = dataset[train_rows].tocsr()
    mean = np.asarray(train.mean(axis=0)).ravel()
    variance = np.asarray(train.power(2).mean(axis=0)).ravel() - mean**2
    panel = np.argsort(variance)[-panel_size:]
    model = TruncatedSVD(n_components=50, n_iter=5, random_state=42)
    embedding = model.fit_transform(train[:, panel]).astype(np.float32)
    knn = NearestNeighbors(n_neighbors=16, algorithm="brute", metric="euclidean", n_jobs=4).fit(embedding)
    n = len(obs)
    projection_rows = []
    projection_cols = []
    for first in range(0, n, 2048):
        last = min(first + 2048, n)
        # First select contiguous backed rows, then columns in memory. A backed
        # two-axis fancy index falls back to loading the full expression matrix.
        projected = model.transform(dataset[first:last][:, panel]).astype(np.float32)
        nearest = knn.kneighbors(projected, return_distance=False)
        # Remove a train node's own profile from its kNN smoothing set.
        for local, node in enumerate(range(first, last)):
            neighbors = nearest[local]
            if training[node]:
                neighbors = neighbors[train_rows[neighbors] != node]
            projection_rows.append(np.full(15, node, dtype=np.int32))
            projection_cols.append(neighbors[:15].astype(np.int32))
    weights = sparse.csr_matrix((np.full(n * 15, 1 / 15, np.float32),
                                 (np.concatenate(projection_rows), np.concatenate(projection_cols))), shape=(n, len(train_rows)))
    def projected_blocks():
        for first in range(0, n, 1024):
            yield weights[first:first + 1024] @ train
    append_csr_group(handle, "layers/" + fold_name, (n, train.shape[1]), projected_blocks())
    model_path = Path("outputs/denoisers") / (held_out + ".npz")
    model_path.parent.mkdir(exist_ok=True)
    np.savez_compressed(model_path, components=model.components_, gene_indices=panel,
                        train_rows=train_rows, train_embeddings=embedding)
    assert not np.isnan(handle["layers/" + fold_name + "/data"][:1024]).any()
    return panel


def main():
    assert json.loads(Path("logs/t00_data_audit.json").read_text())["status"] == "passed", "T00 has not passed"
    spec = yaml.safe_load(Path("experiment_spec.yaml").read_text())
    assert spec["phase_2_observational_benchmark"]["splits"]["strategy"] == "animal_blocked_clean_niche_subgraph"
    target = Path("data/processed/hippo_curated.h5ad")
    temporary = target.with_name(target.name + ".partial")
    assert not target.exists() and not temporary.exists(), "Inspect/reuse existing T01 artifacts before rerunning"
    a = ad.read_h5ad("data/hippo_stereoseq.h5ad", backed="r")
    obs = clean_split(a.obs.copy(), a.obsm["spatial"], a.obsm["guide_counts"], a.uns["guide_loci"], spec)
    obs.to_parquet("outputs/phase1_cell_split_manifest.parquet")
    graphs, macro, spectral_audit = build_graphs(obs, a.obsm["spatial"])
    assert macro.shape == (229775, 32) and np.isfinite(macro).all()
    primary_test = spec["phase_2_observational_benchmark"]["splits"]["primary_test_mouse"]
    fold_audits = []
    for held_out in spec["phase_2_observational_benchmark"]["splits"]["leave_one_mouse_out"]:
        train = obs.is_clean_control.to_numpy() & (obs.mouse_id != held_out).to_numpy()
        r, c = graphs["knn_15"].nonzero()
        keep = train[r] & train[c]
        subgraph = sparse.csr_matrix((np.ones(int(keep.sum()), dtype=np.uint8), (r[keep], c[keep])), shape=graphs["knn_15"].shape)
        key = "train_ctrl_knn15" if held_out == primary_test else "train_ctrl_knn15_lomo_" + held_out
        graphs[key] = subgraph
        minimum = float(obs.min_dist_to_targeting_cell_um.to_numpy()[train].min())
        edge_minimum = float(np.minimum(obs.min_dist_to_targeting_cell_um.to_numpy()[r[keep]], obs.min_dist_to_targeting_cell_um.to_numpy()[c[keep]]).min())
        audit = {"train_mice": sorted(obs.mouse_id[train].astype(str).unique().tolist()), "test_pert_mice": [held_out],
                 "train_targeting_guide_cells": int(obs.is_targeting_guide.to_numpy()[train].sum()),
                 "train_min_dist_to_targeting_um": minimum, "train_edge_min_dist_to_targeting_um": edge_minimum,
                 "train_edges_touching_targeting_or_exposed_cells": int((~train[r[keep]] | ~train[c[keep]]).sum()),
                 "n_train_nodes": int(train.sum()), "n_train_edges": subgraph.nnz}
        assert minimum > 80 and edge_minimum > 80 and audit["train_targeting_guide_cells"] == 0
        fold_audits.append(audit)
    primary = next(v for v in fold_audits if v["test_pert_mice"] == [primary_test])
    primary["leave_one_mouse_out_audits"] = [dict(v) for v in fold_audits]
    primary["train_sections"] = sorted(obs.section_id[obs["split"] == "train_ctrl"].astype(str).unique().tolist())
    primary["test_sections"] = sorted(obs.section_id[obs["split"] == "test_pert"].astype(str).unique().tolist())
    write_json("outputs/phase2_split_audit.json", primary)
    shutil.copyfile("data/hippo_stereoseq.h5ad", temporary)
    with h5py.File(temporary, "a") as handle:
        del handle["obs"]
        ad.io.write_elem(handle, "obs", obs)
        ad.io.write_elem(handle["obsm"], "macro_basis", macro)
        for key, matrix in graphs.items():
            ad.io.write_elem(handle["obsp"], key, matrix)
        handle.move("X", "layers/counts")
        append_csr_group(handle, "X", a.shape, normalized_blocks(a))
        del graphs
        gc.collect()
        primary_panel = None
        for held_out in [primary_test] + [x for x in spec["phase_2_observational_benchmark"]["splits"]["leave_one_mouse_out"] if x != primary_test]:
            name = "denoised" if held_out == primary_test else "denoised_lomo_" + held_out
            panel = denoising_fold(handle, obs, held_out, name)
            if held_out == primary_test:
                primary_panel = panel
        var = a.var.copy()
        var["highly_variable"] = False
        var.iloc[primary_panel, var.columns.get_loc("highly_variable")] = True
        del handle["var"]
        ad.io.write_elem(handle, "var", var)
        ad.io.write_elem(handle["uns"], "macro_basis_composition_types", np.array(TYPES))
        ad.io.write_elem(handle["uns"], "denoising_fit_scope", "train_ctrl clean nodes only, animal-blocked; separate refits for all 3 rotations")
        ad.io.write_elem(handle["uns"], "paracrine_primary_bounds_um", np.array([25.0, 80.0]))
        ad.io.write_elem(handle["uns"], "random_seed", 42)
    a.file.close()
    # Use HDF5 schema checks to avoid loading all three large denoised layers at once.
    with h5py.File(temporary, "r") as handle:
        assert handle["X/data"].dtype == np.float32 and handle["layers/counts/data"].dtype == np.int32
        assert len(handle["obsp/knn_15/data"]) == 229775 * 15
        assert handle["obsm/macro_basis"].shape == (229775, 32)
        assert np.isfinite(handle["obsm/macro_basis"][:]).all()
        for key in ["denoised", "denoised_lomo_GSM8449354", "denoised_lomo_GSM9659884"]:
            assert handle["layers/" + key + "/data"].dtype == np.float32
    assert set(obs.section_id[obs["split"] == "train_ctrl"]).isdisjoint(set(obs.section_id[obs["split"] == "val_ctrl"]))
    temporary.replace(target)
    report = {"task": "T01", "status": "passed", "curated_path": str(target), "n_cells": len(obs),
              "split_counts": obs["split"].value_counts().to_dict(), "spectral_audit": spectral_audit,
              "denoising": "train-only lognorm variance HVGs -> 50D SVD -> 15-neighbor control-only smoothing, self excluded; three independent animal-blocked refits",
              "macro_basis": "16 normalized-Laplacian low-frequency modes + 16 radius-150um composition columns; bandwidth100um; no raw coordinates",
              "phase_1_ceiling_status": "not_yet_computed"}
    write_json("logs/t01_graph_audit.json", report)
    write_json("outputs/t01_graph_audit.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
