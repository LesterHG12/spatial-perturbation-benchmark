"""Stage a compact shared-gene CSR input for the isolated SPAC-seq GPU run."""
from time import perf_counter

import anndata as ad
import h5py
import numpy as np
import pandas as pd

from scripts.prepare_spac_gpu_indomain import RUN, digest
from src.phase2_runtime import save_json
from src.spac_replication import OUT
from src.prepare_spac_seq_raw import DESTINATION

BLOCK = 8192


def map_rows(ids, values):
    old = np.asarray(values, dtype=np.int64)
    keep = old >= 0
    result = np.full(old.shape, -1, dtype=np.int32)
    pos = np.searchsorted(ids, old[keep])
    bounds = pos < len(ids)
    present = bounds & (ids[np.minimum(pos, len(ids) - 1)] == old[keep])
    result[keep] = np.where(present, pos, -1)
    return result


def save_counts(output, source, ids, columns):
    group = output.create_group("X")
    group.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0",
                        "shape": np.asarray([len(ids), len(columns)], np.int64)})
    datasets = [group.create_dataset(name, (0,), maxshape=(None,), dtype="int32",
                                     chunks=(2**18,), compression="lzf", shuffle=True)
                for name in ("data", "indices")]
    pointer = np.empty(len(ids) + 1, dtype=np.int64)
    pointer[0] = 0
    nnz = 0
    for start in np.unique(ids // BLOCK) * BLOCK:
        end = min(int(start) + BLOCK, source.shape[0])
        lo, hi = np.searchsorted(ids, [start, end])
        x = source[start:end][ids[lo:hi] - start][:, columns].tocsr()
        x.sort_indices()
        for array, dst in zip((x.data, x.indices), datasets):
            dst.resize((nnz + x.nnz,))
            dst[nnz:] = array
        pointer[lo + 1:hi + 1] = x.indptr[1:] + nnz
        nnz += x.nnz
    group.create_dataset("indptr", data=pointer, compression="lzf")
    return nnz


def main():
    start = perf_counter()
    with np.load(OUT / "strict_matches.npz", allow_pickle=False) as source:
        graph, negative, library = [source[k] for k in ("graph", "negative", "library")]
    with np.load(RUN / "cohort_manifest.npz", allow_pickle=False) as source:
        frame = {k: source[k] for k in source.files}
    centers, controls = frame["centers"], frame["controls"]
    clean = np.sort(np.concatenate([v for k, v in frame.items() if k.startswith("clean_candidates_")]))
    neighbors = np.r_[graph[centers].ravel(), graph[controls].ravel()]
    receivers = np.unique(neighbors[negative[neighbors]])
    # The factual/counterfactual GAT reads two hops from guide-negative receivers.
    next_rows = receivers
    additions = [receivers]
    for _ in range(2):
        near = graph[next_rows].ravel()
        near = near[(near >= 0) & negative[np.maximum(near, 0)]]
        next_rows = np.unique(near)
        additions.append(next_rows)
    ids = np.unique(np.r_[clean, centers, controls.ravel(), *additions])
    out_graph = map_rows(ids, graph[ids])
    new_centers, new_controls = map_rows(ids, centers), map_rows(ids, controls)
    assert (new_centers >= 0).all() and (new_controls >= 0).all()
    is_clean = np.isin(ids, clean)
    local_negative = negative[ids]
    with h5py.File(DESTINATION, "r") as source:
        fields = ["mouse_id", "cell_type", "guide_target", "is_targeting_guide", "guide_umi_count", "n_targeting_guides"]
        obs = ad.io.read_elem(source["obs"])[fields].iloc[ids].copy()
        obs["source_row"] = ids
        obs["full_library"] = library[ids]
        obs["clean_ctrl_candidate"] = is_clean
        obs["guide_negative"] = local_negative
        assert (obs.full_library > 0).all() and not obs.loc[is_clean, "is_targeting_guide"].any()
        xyz = source["obsm/spatial"][ids] if len(ids) < 1000 else source["obsm/spatial"][:][ids]
        path = RUN / "panel_input.h5ad"
        if path.exists():
            raise FileExistsError(path)
        temp = path.with_name("panel_input.partial.h5ad")
        with h5py.File(temp, "x") as out:
            out.attrs.update({"encoding-type": "anndata", "encoding-version": "0.1.0"})
            ad.io.write_elem(out, "obs", obs)
            ad.io.write_elem(out, "var", pd.DataFrame(index=frame["genes"]))
            ad.io.write_elem(out, "obsm", {"spatial": xyz})
            nnz = save_counts(out, ad.io.sparse_dataset(source["X"]), ids, frame["gene_indices"])
        temp.replace(path)
    np.savez_compressed(RUN / "panel_geometry.npz", graph=out_graph, centers=new_centers,
                        controls=new_controls, guide_negative=local_negative, source_rows=ids)
    with h5py.File(path, "r") as handle:
        x = ad.io.sparse_dataset(handle["X"])
        assert x.shape == (len(ids), 2787)
        assert len(handle["X/data"]) == int(handle["X/indptr"][-1]) == nnz
    save_json(RUN / "panel_staging_audit.json", {
        "n_bins": len(ids), "n_genes": 2787, "n_rna_nonzero": nnz, "n_clean_ctrl_candidates": len(clean),
        "n_matched_centers": len(centers), "h5ad_sha256": digest(path), "bytes": path.stat().st_size,
        "wall_seconds": perf_counter() - start,
        "retained_rows": "all clean-control candidates, exact matched centers and controls, and their required guide-negative receiver context",
    })
    print(f"Staged {len(ids):,} bins × 2,787 genes; {path.stat().st_size / 1024**2:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
