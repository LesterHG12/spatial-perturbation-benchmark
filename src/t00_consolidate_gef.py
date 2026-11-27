"""T00 CPU import of public GEF counts; leaves unavailable biological annotations absent."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONHASHSEED"] = "42"

import argparse
import json
from pathlib import Path
import random

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

random.seed(42)
np.random.seed(42)

GUIDES = {
    "sgrna_C9orf72": "C9orf72", "sgrna_Cfap410": "Cfap410", "sgrna_clu": "Clu",
    "sgrna_dpp5": "Dpp6", "sgrna_fasn": "Fasn", "sgrna_flcn": "Flcn",
    "sgrna_gfap": "Gfap", "sgrna_lrrk2": "Lrrk2", "sgrna_msafe": "safe_harbour_ntc",
    "sgrna_ndufaf": "Ndufaf2", "sgrna_oligo2": "Olig2", "sgrna_rbfox": "Rbfox3",
    "sgrna_rraga": "Rraga", "sgrna_sh3gl2": "Sh3gl2", "sgrna_srf": "Srf",
    "sgrna_stk39": "Stk39", "sgrna_tbk1": "Tbk1", "sgrna_trem2": "Trem2",
}
UNIT_SOURCE = "https://cdn-newfile.stomics.tech/GEF_%28CellBin%29_v2.pdf"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("data/raw/hippo_stereoseq.h5ad"))
    args = p.parse_args()
    assert not args.output.exists(), "Existing raw AnnData must be audited/reused, not overwritten"
    paths = sorted(Path("data/raw/geo").glob("*.gef"))
    assert len(paths) == 3, "All three GEO matrices are required"
    symbols = set()
    observations, coordinates, guide_matrices, sources, stats = [], [], [], [], []
    for path in paths:
        with h5py.File(path) as handle:
            cells = handle["cellBin/cell"][:]
            genes = handle["cellBin/gene"][:]
            names = genes["geneName"].astype(str)
            named = names != ""
            assert len(np.unique(names[named])) == int(named.sum()), "Duplicate nonempty gene names require explicit resolution"
            assert (genes["cellCount"][~named] == 0).all() and (genes["expCount"][~named] == 0).all(), "Unnamed expressed features cannot be discarded"
            assert set(GUIDES).issubset(names), "Expected guide features are missing"
            assert all(not name.startswith("sgrna_") or name in GUIDES for name in names)
            n = len(cells)
            symbols.update(set(names[named]) - set(GUIDES))
            resolution = int(np.asarray(handle.attrs["resolution"]).ravel()[0])
            assert resolution == 500, "Unexpected physical pitch: verify units before conversion"
            xy_native = np.column_stack([cells["x"], cells["y"]])
            xy_um = (xy_native * (resolution / 1000)).astype(np.float32)
            guides = np.zeros((n, len(GUIDES)), dtype=np.int32)
            for j, feature in enumerate(GUIDES):
                gene = genes[np.flatnonzero(names == feature)[0]]
                start, length = int(gene["offset"]), int(gene["cellCount"])
                records = handle["cellBin/geneExp"][start:start + length]
                assert len(np.unique(records["cellID"])) == len(records)
                guides[records["cellID"], j] = records["count"]
                stats.append({"sample_id": path.name.split("_")[0], "guide_feature": feature,
                              "locus": GUIDES[feature], "n_guide_positive_cells": int((guides[:, j] > 0).sum()),
                              "total_guide_umis": int(guides[:, j].sum())})
            umi = guides.sum(axis=1, dtype=np.int32)
            multiplicity = (guides > 0).sum(axis=1)
            targets = np.full(n, "Unassigned", dtype=object)
            single = multiplicity == 1
            targets[single] = np.array(list(GUIDES.values()), dtype=object)[guides[single].argmax(axis=1)]
            targets[multiplicity > 1] = "MultiGuide"
            sample = path.name.split("_")[0]
            chip = path.name.split("_")[1].split(".")[0]
            ids = pd.Index([f"{sample}:{int(c)}" for c in cells["id"]], name="cell_id")
            observations.append(pd.DataFrame({
                "sample_id": sample, "source_chip_id": chip, "source_cell_id": cells["id"],
                "source_x_bin1": cells["x"], "source_y_bin1": cells["y"],
                "source_coordinate_id": [str((int(x) << 32) | int(y)) for x, y in xy_native],
                "guide_target": targets, "guide_umi_count": umi, "guide_multiplicity": multiplicity.astype(np.int8),
                "is_perturbed": umi > 0, "is_edited": umi > 0,
            }, index=ids))
            coordinates.append(xy_um)
            guide_matrices.append(sparse.csr_matrix(guides))
            sources.append({"path": str(path), "sample_id": sample, "source_chip_id": chip,
                            "n_cells": n, "n_features_with_guides": int(named.sum()), "empty_zero_count_gene_padding": int((~named).sum()), "resolution_nm": resolution,
                            "source_cell_type_labels": handle["cellBin/cellTypeList"][:].astype(str).tolist(),
                            "cell_type_ids": np.unique(cells["cellTypeID"]).tolist(),
                            "cluster_ids": np.unique(cells["clusterID"]).tolist()})
    obs = pd.concat(observations)
    assert len(obs) == 229775 and obs.index.is_unique
    assert len(GUIDES) == 18
    var = pd.DataFrame(index=pd.Index(sorted(symbols), name="gene_symbol"))
    # No mouse/section/subtype/region values are inferred from chip identity or clusters.
    annotation_path = Path("data/raw/hippo_cell_annotations.parquet")
    if annotation_path.exists():
        annotations = pd.read_parquet(annotation_path)
        if "cell_id" in annotations:
            annotations = annotations.set_index("cell_id")
        required = ["mouse_id", "section_id", "cell_type", "anatomical_region"]
        assert annotations.index.is_unique and set(required).issubset(annotations)
        assert obs.index.isin(annotations.index).all(), "Annotation table does not cover all source cell IDs"
        assert not annotations.loc[obs.index, required].isna().any().any()
        obs = obs.join(annotations[required], how="left", validate="one_to_one")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".partial")
    assert not temporary.exists(), "Inspect the previous partial conversion before retrying"
    stub = ad.AnnData(X=sparse.csr_matrix((len(obs), len(var)), dtype=np.int32), obs=obs, var=var)
    stub.obsm["spatial"] = np.vstack(coordinates)
    stub.obsm["guide_counts"] = sparse.vstack(guide_matrices, format="csr")
    stub.uns["guide_features"] = np.array(list(GUIDES))
    stub.uns["guide_loci"] = np.array(list(GUIDES.values()))
    stub.uns["spatial_units"] = "micrometers"
    stub.uns["coordinate_conversion"] = "native GEF coordinates * resolution_nm / 1000; resolution_nm = 500"
    stub.uns["coordinate_unit_source"] = UNIT_SOURCE
    stub.uns["annotation_status"] = "provided" if annotation_path.exists() else "missing_mouse_section_subtype_region"
    stub.uns["guide_alias_provenance"] = "Author vignette guide-feature spellings + GEO GSE274447 locus list; aliases retained in guide_features"
    stub.uns["source_format"] = "raw integer counts; guide features held separately in obsm['guide_counts']"
    stub.write_h5ad(temporary, compression="gzip")
    del stub
    # Append sparse count blocks directly to HDF5, avoiding a dense N x G allocation.
    with h5py.File(temporary, "a") as output:
        del output["X"]
        group = output.create_group("X")
        group.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0", "shape": (len(obs), len(var))})
        data = group.create_dataset("data", shape=(0,), maxshape=(None,), dtype="int32", compression="gzip")
        indices = group.create_dataset("indices", shape=(0,), maxshape=(None,), dtype="int32", compression="gzip")
        indptr = np.zeros(len(obs) + 1, dtype=np.int64)
        row_base, nnz = 0, 0
        for path in paths:
            with h5py.File(path) as handle:
                cells = handle["cellBin/cell"][:]
                names = handle["cellBin/gene"]["geneName"].astype(str)
                gene_map = var.index.get_indexer(names)
                offsets = np.append(cells["offset"].astype(np.int64), len(handle["cellBin/cellExp"]))
                assert np.array_equal(np.diff(offsets), cells["geneCount"])
                for first in range(0, len(cells), 4096):
                    last = min(first + 4096, len(cells))
                    start, end = int(offsets[first]), int(offsets[last])
                    records = handle["cellBin/cellExp"][start:end]
                    assert not ((names[records["geneID"]] == "") & (records["count"] > 0)).any()
                    mapped = gene_map[records["geneID"]]
                    matrix = sparse.csr_matrix((records["count"].astype(np.int32),
                                                np.maximum(mapped, 0).astype(np.int32),
                                                offsets[first:last + 1] - start), shape=(last - first, len(var)))
                    matrix.data[mapped < 0] = 0  # guide counts are not expression features
                    matrix.eliminate_zeros()
                    matrix.sum_duplicates()
                    matrix.sort_indices()
                    stop = nnz + matrix.nnz
                    data.resize((stop,))
                    indices.resize((stop,))
                    data[nnz:stop], indices[nnz:stop] = matrix.data, matrix.indices
                    indptr[row_base + first + 1:row_base + last + 1] = matrix.indptr[1:] + nnz
                    nnz = stop
                row_base += len(cells)
                print(f"Imported {path.name}: {len(cells):,} cells", flush=True)
        group.create_dataset("indptr", data=indptr, compression="gzip")
        assert indptr[-1] == len(data) == len(indices)
    # Validate through the public backed AnnData reader before publishing the file.
    check = ad.read_h5ad(temporary, backed="r")
    assert check.shape == (229775, len(var)) and check.X.dtype == np.int32
    assert np.isfinite(check.obsm["spatial"]).all()
    check.file.close()
    temporary.replace(args.output)
    Path("outputs").mkdir(exist_ok=True)
    pd.DataFrame(stats).to_csv("outputs/t00_guide_counts_by_sample.csv", index=False)
    report = {"sources": sources, "n_cells": len(obs), "n_genes": len(var), "count_nnz": nnz,
              "n_loci": len(GUIDES), "n_guide_positive_cells": int(obs.is_perturbed.sum()),
              "n_multi_guide_cells": int((obs.guide_multiplicity > 1).sum()),
              "missing_annotation_columns": [c for c in ["mouse_id", "section_id", "cell_type", "anatomical_region"] if c not in obs],
              "raw_anndata": str(args.output), "curation_complete": False}
    Path("outputs/t00_source_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
