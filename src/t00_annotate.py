"""CPU reference label transfer and BANKSY domain annotation, with uncertainty/provenance."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONHASHSEED"] = "42"
os.environ["MPLBACKEND"] = "Agg"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import gc
import json
from pathlib import Path
import random
import shutil
import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import torch
from banksy.initialize_banksy import initialize_banksy
from banksy.embed_banksy import generate_banksy_matrix

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.backends.cudnn.deterministic = True
threadpool_limits(4)

MARKERS = {"Slc17a7": "Excitatory", "Gad1": "Interneuron", "Aqp4": "Astrocyte", "Plp1": "Oligo",
           "Pdgfra": "OPC", "Cx3cr1": "Microglia", "Cldn5": "Endothelial"}
REGION_MARKERS = {"CA1": ["Fibcd1", "Wfs1"], "CA3": ["Bok"], "DG": ["Prox1", "C1ql2"], "White_Matter": ["Mbp"]}


def type_from_alias(alias):
    label = alias.split("_", 1)[1]
    for text, cell_type in [("Astro", "Astrocyte"), ("OPC", "OPC"), ("Oligo", "Oligo"),
                            ("Micro", "Microglia"), ("Endo", "Endothelial"), ("VLMC", "VLMC"),
                            ("Peri", "Pericyte"), ("SMC", "SMC"), ("CA1", "CA1_Pyr"),
                            ("CA3", "CA3_Pyr"), ("DG", "DG_Granule"), ("SUB", "Subiculum_Pyr"),
                            ("ProS", "Subiculum_Pyr")]:
        if text in label:
            return cell_type
    if any(t in label for t in ["Lamp5", "Pvalb", "Sst", "Vip", "Sncg", "Meis2", "Pax6", "GABA"]):
        return "Interneuron"
    if int(alias.split("_", 1)[0]) < 119:
        return "Interneuron"
    return "Cortical_Pyr"


def main():
    Path("outputs").mkdir(exist_ok=True)
    a = ad.read_h5ad("data/raw/hippo_stereoseq.h5ad", backed="r")
    obs = a.obs.copy()
    xy = a.obsm["spatial"]
    obs["mouse_id"] = obs.sample_id.astype(str)  # explicit user clarification: GEO accession is the block
    obs["section_id"] = obs.sample_id.astype(str) + "_section1"
    obs["spatial_isolate"] = False
    section_audit = {}
    idx = np.flatnonzero(obs.sample_id == "GSM8449354")
    pairs = cKDTree(xy[idx]).query_pairs(150.0, output_type="ndarray")
    graph = sparse.coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(len(idx), len(idx)))
    n_components, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    main_components = np.flatnonzero(sizes >= 100)
    assert len(main_components) == 2, f"Expected two tissue components; observed sizes {sizes.tolist()}"
    # Sort large components by their smallest original cell ID, not eigenvector sign or arbitrary graph labels.
    main_components = sorted(main_components, key=lambda c: int(obs.source_cell_id.iloc[idx[labels == c]].min()))
    for j, c in enumerate(main_components):
        obs.loc[obs.index[idx[labels == c]], "section_id"] = f"GSM8449354_section{j + 1}"
    isolates = ~np.isin(labels, main_components)
    isolate_audit = []
    for local_i in np.flatnonzero(isolates):
        distances = [float(cKDTree(xy[idx[labels == c]]).query(xy[idx[local_i]])[0]) for c in main_components]
        j = int(np.argmin(distances))
        obs.loc[obs.index[idx[local_i]], "section_id"] = f"GSM8449354_section{j + 1}"
        obs.loc[obs.index[idx[local_i]], "spatial_isolate"] = True
        isolate_audit.append({"cell_id": obs.index[idx[local_i]], "nearest_tissue_distance_um": distances[j],
                              "rule": "retain raw cell, assign nearest main tissue component, exclude from analysis"})
    obs["analysis_eligible"] = ~obs.spatial_isolate
    section_audit = {"radius_um": 150.0, "all_component_sizes": sorted(sizes.tolist(), reverse=True), "isolates": isolate_audit,
                     "section_counts": obs.section_id.value_counts().to_dict(), "mouse_block_counts": obs.mouse_id.value_counts().to_dict()}
    assert obs.section_id.nunique() == 4 and obs.mouse_id.nunique() == 3
    print("Section audit:", json.dumps(section_audit), flush=True)
    del pairs, graph

    reference = pd.read_csv("data/raw/reference/allen_10x_trimmed_means.csv", index_col=0).astype(np.float32)
    reference = reference.loc[reference.index.intersection(a.var_names)]
    held_out_markers = set(MARKERS) | {"Cspg4", "Mog"} | {g for genes in REGION_MARKERS.values() for g in genes}
    type_labels = pd.Series({c: type_from_alias(c) for c in reference.columns})
    # Allen's published aliases place OPCs inside the broad Oligo subclass.
    # Refine the reference labels using its precursor versus myelin markers;
    # none of these marker genes participates in the query transfer panel.
    for alias in reference.columns:
        if type_labels[alias] == "Oligo" and reference.loc["Pdgfra", alias] > reference.loc["Plp1", alias] and reference.loc["Cspg4", alias] > reference.loc["Mog", alias]:
            type_labels[alias] = "OPC"
    balanced_reference = reference.T.groupby(type_labels, sort=True).mean()
    specificity = balanced_reference - balanced_reference.mean(axis=0)
    selected_genes = []
    for label in balanced_reference.index:
        candidates = specificity.loc[label].sort_values(ascending=False).index
        selected_genes.extend(candidates[~candidates.isin(held_out_markers)][:100])
    candidates = reference.var(axis=1).sort_values(ascending=False).index
    selected_genes.extend(candidates[~candidates.isin(held_out_markers)])
    panel = pd.Index(list(dict.fromkeys(selected_genes))[:2000])
    assert len(panel) == 2000
    centroids = balanced_reference[panel]
    # Rank correlation nearest-centroid label transfer; tied zero ranks handle spatial dropout.
    centroids_rank = rankdata(centroids.to_numpy(), axis=1).astype(np.float32)
    centroids_rank -= centroids_rank.mean(axis=1, keepdims=True)
    centroids_rank /= np.linalg.norm(centroids_rank, axis=1, keepdims=True)
    result, top_score, margins = [], [], []
    marker_values = np.zeros((len(obs), len(MARKERS)), dtype=np.float32)
    region_genes = list(dict.fromkeys(g for genes in REGION_MARKERS.values() for g in genes))
    region_values = np.zeros((len(obs), len(region_genes)), dtype=np.float32)
    selected = a.var_names.get_indexer(panel)
    marker_indices = a.var_names.get_indexer(list(MARKERS))
    region_indices = a.var_names.get_indexer(region_genes)
    assert (marker_indices >= 0).all() and (region_indices >= 0).all()
    for first in range(0, len(obs), 2048):
        last = min(first + 2048, len(obs))
        block = a.X[first:last].tocsr()
        library = np.asarray(block.sum(axis=1)).ravel().astype(np.float32)
        scale = 1e4 / np.maximum(library, 1)
        dense = block[:, selected].toarray().astype(np.float32)
        ranks = rankdata(dense, axis=1).astype(np.float32)
        ranks -= ranks.mean(axis=1, keepdims=True)
        ranks /= np.maximum(np.linalg.norm(ranks, axis=1, keepdims=True), 1e-8)
        scores = ranks @ centroids_rank.T
        order = np.argsort(scores, axis=1)
        best = order[:, -1]
        result.extend(centroids.index.to_numpy()[best])
        top_score.extend(scores[np.arange(last - first), best])
        margins.extend(scores[np.arange(last - first), best] - scores[np.arange(last - first), order[:, -2]])
        marker_values[first:last] = np.log1p(block[:, marker_indices].toarray() * scale[:, None])
        region_values[first:last] = np.log1p(block[:, region_indices].toarray() * scale[:, None])
    obs["cell_type"] = pd.Categorical(result)
    obs["label_transfer_spearman"] = np.array(top_score, dtype=np.float32)
    obs["label_transfer_margin"] = np.array(margins, dtype=np.float32)
    obs["annotation_low_confidence"] = (obs.label_transfer_spearman < 0.1) | (obs.label_transfer_margin < 0.02)
    # Marker validation uses genes excluded from the transfer panel.
    marker_table = pd.DataFrame(marker_values, columns=list(MARKERS), index=obs.index).groupby(obs.cell_type, observed=True).mean()
    marker_table.to_csv("outputs/t00_celltype_marker_means.csv")
    marker_validation = {}
    excitatory = {"CA1_Pyr", "CA3_Pyr", "DG_Granule", "Subiculum_Pyr", "Cortical_Pyr"}
    clean = (obs.guide_umi_count.to_numpy() == 0) & obs.analysis_eligible.to_numpy()
    for j, (gene, expected) in enumerate(MARKERS.items()):
        group = obs.cell_type.isin(excitatory).to_numpy() if expected == "Excitatory" else (obs.cell_type == expected).to_numpy()
        inside = marker_values[group & clean, j]
        outside = marker_values[~group & clean, j]
        marker_validation[gene] = {"expected_type": expected, "n_control_cells": len(inside),
                                   "mean_expected": float(inside.mean()) if len(inside) else None,
                                   "mean_other": float(outside.mean()) if len(outside) else None,
                                   "pass": bool(len(inside) > 0 and inside.mean() > outside.mean())}
    # Save transferable cell labels even if marker assertions fail; never claim T00 passed early.
    obs.to_parquet("data/processed/hippo_annotations_partial.parquet")
    report = {"status": "running_domain_annotation", "section_derivation": section_audit,
              "reference": "Allen Mouse Whole Cortex and Hippocampus 10x (official trimmed means)",
              "reference_reason": "GSE274058 file list contains unlabeled feature/barcode matrices only",
              "label_transfer": "rank-correlation nearest cell-type centroid; 100 specific reference genes per type, filled to 2000 by reference variance; validation markers withheld",
              "reference_alias_to_celltype": type_labels.to_dict(), "marker_validation": marker_validation,
              "celltype_counts": obs.cell_type.value_counts().to_dict(),
              "low_confidence_cells": int(obs.annotation_low_confidence.sum())}
    Path("outputs/phase0_annotation_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Marker validation:", json.dumps(marker_validation), flush=True)
    assert all(v["pass"] for v in marker_validation.values()), "Reference transfer failed independent marker enrichment; inspect outputs/phase0_annotation_audit.json"

    obs["banksy_domain"] = ""
    obs["anatomical_region"] = "Unresolved"
    domain_audit = []
    # Limit BANKSY to a predeclared 500-gene reference-variable panel to bound CPU memory.
    domain_panel = panel[:500].union(pd.Index(region_genes), sort=False)
    domain_idx = a.var_names.get_indexer(domain_panel)
    for section in sorted(obs.section_id.unique()):
        rows = np.flatnonzero((obs.section_id == section).to_numpy() & obs.analysis_eligible.to_numpy())
        raw = a.X[rows].tocsr()
        library = np.asarray(raw.sum(axis=1)).ravel().astype(np.float32)
        matrix = raw[:, domain_idx].astype(np.float32)
        matrix = sparse.diags(1e4 / np.maximum(library, 1)) @ matrix
        matrix.data = np.log1p(matrix.data)
        tissue = ad.AnnData(X=matrix.toarray(), obs=obs.iloc[rows].copy())
        tissue.var_names = domain_panel
        tissue.obsm["spatial"] = xy[rows]
        tissue.obs["x"], tissue.obs["y"] = xy[rows, 0], xy[rows, 1]
        print(f"BANKSY {section}, {len(rows):,} cells: lambda=0.8, k=15, m=0", flush=True)
        bd = initialize_banksy(tissue, ("x", "y", "spatial"), num_neighbours=15, max_m=0,
                               plt_edge_hist=False, plt_nbr_weights=False, plt_agf_angles=False, plt_theta=False)
        bd, bmatrix = generate_banksy_matrix(tissue, bd, [0.8], max_m=0, verbose=False)
        embedding = PCA(n_components=20, svd_solver="randomized", random_state=42).fit_transform(bmatrix.X).astype(np.float32)
        small = ad.AnnData(X=embedding)
        sc.pp.neighbors(small, n_neighbors=30, use_rep="X", random_state=42, transformer="sklearn")
        sc.tl.leiden(small, resolution=0.5, random_state=42, flavor="igraph", n_iterations=2, directed=False)
        clusters = small.obs.leiden.astype(str).to_numpy()
        z = region_values[rows].copy()
        z = (z - z.mean(axis=0)) / np.maximum(z.std(axis=0), 1e-5)
        for cluster in sorted(np.unique(clusters)):
            member = clusters == cluster
            scores = {r: float(z[member][:, [region_genes.index(g) for g in gs]].mean()) for r, gs in REGION_MARKERS.items()}
            region = max(scores, key=scores.get)
            if scores[region] < 0.25:
                region = "Unresolved"
            obs.loc[obs.index[rows[member]], "banksy_domain"] = section + ":" + cluster
            obs.loc[obs.index[rows[member]], "anatomical_region"] = region
            domain_audit.append({"section": section, "domain": cluster, "n_cells": int(member.sum()), "region": region, "marker_zscores": scores})
        del raw, matrix, tissue, bd, bmatrix, embedding, small
        gc.collect()
    obs["anatomical_zone"] = obs.anatomical_region
    obs.to_parquet("data/raw/hippo_cell_annotations.parquet")
    for column in ["mouse_id", "section_id", "cell_type", "anatomical_region", "anatomical_zone", "banksy_domain"]:
        obs[column] = obs[column].astype("category")
    a.file.close()
    output = Path("data/hippo_stereoseq.h5ad")
    assert not output.exists(), "Annotated object exists; audit/reuse it explicitly"
    shutil.copyfile("data/raw/hippo_stereoseq.h5ad", output)
    with h5py.File(output, "a") as handle:
        del handle["obs"]
        ad.io.write_elem(handle, "obs", obs)
        del handle["uns/annotation_status"]
        ad.io.write_elem(handle["uns"], "annotation_status", "deterministic_inference_with_uncertainty")
    report.update({"status": "annotated", "n_cells": len(obs), "n_sections": obs.section_id.nunique(),
                   "n_mouse_blocks": obs.mouse_id.nunique(), "domains": domain_audit,
                   "banksy": {"lambda": 0.8, "k": 15, "max_m": 0, "pca_components": 20, "leiden_resolution": 0.5, "seed": 42},
                   "anatomical_region_counts": obs.anatomical_region.value_counts().to_dict(), "output": str(output)})
    Path("outputs/phase0_annotation_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "output": str(output), "n_cells": len(obs)}, indent=2))


if __name__ == "__main__":
    main()
