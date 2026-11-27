"""Assemble the public SPAC-seq lung RNA, guide counts and annotations on disk."""
import argparse
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

SOURCE = Path("data/raw/spac_seq_source")
DESTINATION = Path("data/raw/spac_seq.h5ad")
SAMPLES = {
    "Lung_Metastasis_M001": "lm992_cell_annotated.csv",
    "Lung_Metastasis_M002": "lm994_cell_annotated.csv",
    "Lung_Metastasis_M003": "lm993_cell_annotated.csv",
}
NTC = "non_targeting_control"
MATRIX_BLOCK = 1024 * 1024
PORTAL = "https://spac.pku-genomics.org/#/download"
PUBLICATION = "https://doi.org/10.1016/j.cell.2026.04.049"


def provenance(path):
    record = json.loads(path.with_suffix(path.suffix + ".provenance.json").read_text(encoding="utf-8"))
    assert record["bytes"] == path.stat().st_size > 0
    assert len(record["sha256"]) == 64
    return record


def raw_axes(path):
    with h5py.File(path, "r") as f:
        assert f["X"].attrs["encoding-type"] == "csr_matrix"
        shape = tuple(f["X"].attrs["shape"])
        assert f["X/indptr"].shape == (shape[0] + 1,)
        assert int(f["X/indptr"][-1]) == len(f["X/data"]) == len(f["X/indices"])
        obs, var = ad.io.read_elem(f["obs"]), ad.io.read_elem(f["var"])
        assert shape == (len(obs), len(var)) and obs.index.is_unique
        return obs, var, len(f["X/data"])


def join_guides(path, obs, reference_features):
    with h5py.File(path, "r") as f:
        original = ad.io.read_elem(f["X"]).tocsr()
        index = ad.io.read_elem(f["obs"]).index
        features = ad.io.read_elem(f["var"]).index.astype(str)
    assert index.is_unique and features.is_unique
    if reference_features is not None:
        np.testing.assert_array_equal(features, reference_features)
    original.eliminate_zeros()
    assert np.isfinite(original.data).all() and (original.data >= 0).all()
    assert np.equal(original.data, np.floor(original.data)).all()
    original = original.astype(np.int32)
    locations = obs.index.get_indexer(index)
    available = locations >= 0
    positive_no_rna = int(np.count_nonzero(original[~available].getnnz(1)))
    hits = original[available].tocoo()
    aligned = sparse.csr_matrix((hits.data, (locations[available][hits.row], hits.col)),
                                shape=(len(obs), len(features)), dtype=np.int32)
    measurement_available = np.zeros(len(obs), dtype=bool)
    measurement_available[locations[available]] = True
    source_target = features.to_series().str.extract(r"^sg(.+)_[0-9]+$", expand=False)
    assert source_target.notna().all()
    targets = source_target.where(source_target.ne("non-targeting"), NTC).to_numpy()
    loci = pd.Index(sorted(set(targets) - {NTC}) + [NTC])
    target_id = loci.get_indexer(targets)
    mapping = sparse.csr_matrix((np.ones(len(features), dtype=np.int32), (np.arange(len(features)), target_id)),
                                shape=(len(features), len(loci)))
    counts = aligned @ mapping
    targeting = counts[:, :-1].tocsr()
    n_targets = np.diff(targeting.indptr)
    multiplicity = np.diff(aligned.indptr)
    positive = n_targets > 0
    umi = np.asarray(aligned.sum(1)).ravel()
    target = np.full(len(obs), "uninfected", dtype=object)
    target[~positive & (umi > 0)] = NTC
    target[n_targets > 1] = "multi_target"
    one = n_targets == 1
    target[one] = loci.to_numpy()[targeting.indices[targeting.indptr[:-1][one]]]
    diag = {"guide_rows": len(index), "guide_rna_overlap": int(available.sum()),
            "guide_positive_without_rna": positive_no_rna, "single_target_barcodes": int(one.sum()),
            "multi_target_barcodes": int((n_targets > 1).sum()), "ntc_only_barcodes": int((target == NTC).sum())}
    flags = {"guide_target": target, "guide_umi_count": umi, "guide_multiplicity": multiplicity,
             "n_targeting_guides": np.diff(aligned[:, targets != NTC].tocsr().indptr),
             "n_distinct_targeting_loci": n_targets, "is_perturbed": positive, "is_edited": positive,
             "is_targeting_guide": positive, "guide_measurement_available": measurement_available}
    return aligned, counts, features, loci, flags, diag


def prepare_sample(parent, reference_genes, reference_features):
    rna = parent / "filtered_gene_bc_matrix.h5"
    guide = parent / "filtered_guide_bc_matrix.h5"
    annotation = parent / SAMPLES[parent.name]
    source_records = {role: provenance(path) for role, path in (
        ("rna", rna), ("guides", guide), ("annotation", annotation),
    )}
    obs, var, nnz = raw_axes(rna)
    assert pd.Index(var.gene_ids).is_unique
    if reference_genes is not None:
        np.testing.assert_array_equal(var.gene_ids, reference_genes.gene_ids)
        np.testing.assert_array_equal(var.index, reference_genes.index)
    types = pd.read_csv(annotation).set_index("index").cell_type
    assert types.index.is_unique
    obs["cell_type"] = types.reindex(obs.index).fillna("Unannotated").astype("category")
    obs["author_cell_type_available"] = obs.index.isin(types.index)
    barcode_coords = obs.index.to_series().str.extract(r"^s_008um_(\d+)_(\d+)-\d+$")
    assert barcode_coords.notna().all().all()
    np.testing.assert_array_equal(barcode_coords.to_numpy(dtype=int), obs[["array_row", "array_col"]].to_numpy())
    xy = obs[["array_col", "array_row"]].to_numpy(dtype=np.float32) * 8
    aligned, counts, features, loci, flags, audit = join_guides(guide, obs, reference_features)
    for key, value in flags.items():
        obs[key] = value
    obs["guide_target"] = obs.guide_target.astype("category")
    obs["mouse_id"] = parent.name.rsplit("_", 1)[-1]
    obs["section_id"] = parent.name
    obs["sample_id"] = parent.name
    obs["anatomical_region"] = "Lung"
    obs["source_barcode"] = obs.index.to_numpy()
    obs.index = parent.name + ":" + obs.index.astype(str)
    audit.update({"sample": parent.name, "mouse_id": obs.mouse_id.iloc[0], "n_rna_bins": len(obs),
                  "n_annotated_rna_bins": int(obs.author_cell_type_available.sum()), "rna_nnz": nnz,
                  "source_files": source_records})
    print(f"{parent.name}: {len(obs):,} RNA bins; {audit['n_annotated_rna_bins']:,} with author labels", flush=True)
    return {"obs": obs, "var": var, "xy": xy, "aligned": aligned, "counts": counts,
            "features": features, "loci": loci, "rna": rna, "audit": audit}


def write_rna(handle, prepared, n_obs, n_var):
    group = handle.create_group("X")
    group.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0",
                        "shape": np.array([n_obs, n_var], dtype=np.int64)})
    nnz = sum(item["audit"]["rna_nnz"] for item in prepared)
    values = group.create_dataset("data", (nnz,), dtype="int32", chunks=(min(nnz, MATRIX_BLOCK),), compression="lzf", shuffle=True)
    indices = group.create_dataset("indices", (nnz,), dtype="int32", chunks=(min(nnz, MATRIX_BLOCK),), compression="lzf", shuffle=True)
    indptr = group.create_dataset("indptr", (n_obs + 1,), dtype="int64", compression="lzf")
    row_offset, value_offset = 0, 0
    indptr[0] = 0
    for item in prepared:
        with h5py.File(item["rna"], "r") as source:
            x = source["X"]
            length = len(x["data"])
            n_rows = len(item["obs"])
            for start in range(0, length, MATRIX_BLOCK):
                end = min(start + MATRIX_BLOCK, length)
                data = x["data"][start:end]
                assert np.isfinite(data).all() and (data >= 0).all() and (data < 2**31).all()
                assert np.equal(data, np.floor(data)).all(), "Expected raw author UMI counts"
                block = slice(value_offset + start, value_offset + end)
                values[block] = data.astype(np.int32, copy=False)
                indices[block] = x["indices"][start:end]
            indptr[row_offset + 1:row_offset + n_rows + 1] = x["indptr"][1:].astype(np.int64) + value_offset
            row_offset += n_rows
            value_offset += length
        print(f"Copied {item['audit']['sample']} RNA counts: {length:,} sparse entries", flush=True)
    assert row_offset == n_obs and value_offset == nnz


def assemble(source, destination):
    if destination.exists():
        raise FileExistsError(destination)
    partial = destination.with_suffix(".partial.h5ad")
    if partial.exists():
        raise FileExistsError(partial)
    prepared = []
    for key in SAMPLES:
        prepared.append(prepare_sample(source / key, prepared[0]["var"] if prepared else None,
                                       prepared[0]["features"] if prepared else None))
    obs = pd.concat([item["obs"] for item in prepared], verify_integrity=True)
    for column in ("cell_type", "guide_target", "mouse_id", "section_id", "sample_id", "anatomical_region"):
        obs[column] = obs[column].astype("category")
    var = prepared[0]["var"].copy()
    var["gene_symbol"] = var.index.astype(str)
    var.index = ad.utils.make_index_unique(var.index.astype(str))
    sources = [item["audit"] for item in prepared]
    with h5py.File(partial, "x") as handle:
        handle.attrs.update({"encoding-type": "anndata", "encoding-version": "0.1.0"})
        ad.io.write_elem(handle, "obs", obs)
        ad.io.write_elem(handle, "var", var)
        ad.io.write_elem(handle, "obsm", {
            "spatial": np.vstack([item["xy"] for item in prepared]),
            "guide_counts": sparse.vstack([item["counts"] for item in prepared], format="csr"),
            "guide_feature_counts": sparse.vstack([item["aligned"] for item in prepared], format="csr"),
        }, dataset_kwargs={"compression": "lzf"})
        ad.io.write_elem(handle, "uns", {
            "guide_loci": prepared[0]["loci"].to_numpy().astype(str),
            "guide_features": prepared[0]["features"].to_numpy().astype(str),
            "control_guide_label": NTC,
            "source_format": "SPAC-seq authors' processed Visium HD count matrices and cell-type tables",
            "cohort": "MC38 lung metastasis, three mouse samples",
            "observation_unit": "8-micrometre Visium HD bin",
            "source_portal": PORTAL, "publication": PUBLICATION, "spatial_units": "um",
            "coordinate_conversion": "x = array_col * 8; y = array_row * 8; within each section",
            "guide_call_definition": "catalog guide-feature positive count; no additional perturbation calling",
        })
        write_rna(handle, prepared, len(obs), len(var))
    checked = ad.read_h5ad(partial, backed="r")
    try:
        assert checked.shape == (len(obs), len(var))
        assert checked.obs_names.is_unique and checked.var_names.is_unique
        assert checked.obsm["spatial"].shape == (len(obs), 2)
        np.testing.assert_array_equal(checked.obs.guide_umi_count, np.asarray(checked.obsm["guide_counts"].sum(1)).ravel())
        assert set(checked.obs.mouse_id) == {"M001", "M002", "M003"}
    finally:
        checked.file.close()
    partial.replace(destination)
    record = {"path": str(destination), "n_bins": len(obs), "n_genes": len(var),
              "n_guide_features": len(prepared[0]["features"]), "n_guide_loci_including_ntc": len(prepared[0]["loci"]),
              "bytes": destination.stat().st_size, "samples": sources, "source_portal": PORTAL,
              "publication": PUBLICATION, "rna_units": "raw integer UMI counts",
              "observation_unit": "8-um Visium HD bin", "annotation_policy": "published labels; missing labels are Unannotated"}
    destination.with_suffix(".h5ad.provenance.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{destination}: verified AnnData with {len(obs):,} bins × {len(var):,} genes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    args = parser.parse_args()
    assemble(args.source, args.output)
