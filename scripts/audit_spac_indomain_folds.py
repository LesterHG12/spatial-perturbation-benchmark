"""Audit mouse-blocked clean-control graphs for SPAC-seq observational training."""
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


ROOT = Path("outputs/spac_replication/gpu_indomain")


def main():
    data = ad.read_h5ad(ROOT / "panel_input.h5ad", backed="r")
    obs = data.obs
    with np.load(ROOT / "panel_geometry.npz", allow_pickle=False) as geometry:
        graph = geometry["graph"]
        source_rows = geometry["source_rows"]
    with np.load(ROOT / "cohort_manifest.npz", allow_pickle=False) as manifest:
        evaluation_mice = manifest["mouse"]
        centers = manifest["centers"]
        high = manifest["high_scored"]
    np.testing.assert_array_equal(obs.source_row.to_numpy(), source_rows)
    mice = obs.mouse_id.astype(str).to_numpy()
    clean = obs.clean_ctrl_candidate.to_numpy(dtype=bool)
    targeting = obs.is_targeting_guide.to_numpy(dtype=bool)
    assert not targeting[clean].any()
    assert graph.shape == (len(obs), 15)
    results = []
    for heldout in sorted(set(mice)):
        train = clean & (mice != heldout)
        val = clean & (mice == heldout)
        train_rows = np.flatnonzero(train)
        neighbors = graph[train_rows]
        valid = neighbors >= 0
        destinations = neighbors[valid]
        keep = train[destinations]
        source = np.broadcast_to(train_rows[:, None], neighbors.shape)[valid]
        assert not targeting[source[keep]].any()
        assert not targeting[destinations[keep]].any()
        assert (mice[source[keep]] == mice[destinations[keep]]).all()
        assert set(mice[train]).isdisjoint(set(mice[val]))
        eval_mask = evaluation_mice == heldout
        results.append({
            "heldout_mouse": heldout,
            "train_mice": sorted(set(mice[train])),
            "train_nodes": int(train.sum()),
            "val_nodes": int(val.sum()),
            "train_edges": int(keep.sum()),
            "train_targeting_nodes": int(targeting[train].sum()),
            "train_edges_touching_targeting_cells": int(targeting[destinations[keep]].sum()),
            "evaluation_centers": int(eval_mask.sum()),
            "high_locus_centers": int((eval_mask & high).sum()),
        })
    data.file.close()
    output = ROOT / "mit_engaging"
    output.mkdir(parents=True, exist_ok=True)
    (output / "fold_graph_audit.json").write_text(
        json.dumps({"folds": results, "center_count": len(centers),
                    "clean_distance_provenance": "../cohort_counts.csv"}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
