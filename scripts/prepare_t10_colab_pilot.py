"""Export the covered T10 panel from the frozen Mouse 2 training split."""

import hashlib
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MOUSE = "GSM9659883"


def main():
    processed = ROOT / "data/processed"
    out = ROOT / "outputs/phase4_colab"
    out.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "outputs/primary_evaluation_loci.json"
    loci = json.loads(manifest.read_text())["all_loci"]
    prior_path = processed / "mouse_tf_regulons.parquet"
    prior = pd.read_parquet(prior_path, columns=["source", "target", "directed"])
    direct = prior[prior.directed & prior.source.isin(loci) & prior.source.ne(prior.target)]
    direct = direct[["source", "target"]].drop_duplicates()

    with h5py.File(processed / "phase2_input.h5", "r") as source:
        genes = pd.Index(ad.io.read_elem(source["genes_all"]).astype(str))
        union = ad.io.read_elem(source["full_gene_indices"])
        modeled = genes[union[source[f"fold_features/{MOUSE}"][:]]]
        phase2_obs = ad.io.read_elem(source["obs"])
    with h5py.File(processed / "phase3_input.h5", "r") as source:
        lr = set(genes[source["lr_mask"][:]])

    usable = direct[direct.source.isin(modeled) & direct.target.isin(modeled)]
    coverage = pd.DataFrame({"locus": loci})
    coverage["outgoing_collectri"] = coverage.locus.map(direct.groupby("source").size()).fillna(0).astype(int)
    coverage["outgoing_modeled"] = coverage.locus.map(usable.groupby("source").size()).fillna(0).astype(int)
    coverage["outgoing_modeled_lr"] = coverage.locus.map(usable[usable.target.isin(lr)].groupby("source").size()).fillna(0).astype(int)
    coverage["primary_locus"] = coverage.locus.isin(json.loads(manifest.read_text())["high_loci"])
    coverage.to_csv(out / "t10_collectri_coverage.csv", index=False)

    panel = modeled[modeled.isin(set(usable.source) | set(usable.target))]
    columns = genes.get_indexer(panel)
    with h5py.File(processed / "hippo_curated.h5ad", "r") as source:
        obs = ad.io.read_elem(source["obs"])
        assert obs.index.equals(phase2_obs.index)
        assert np.array_equal(ad.io.read_elem(source["var"]).index.astype(str), genes)
        train = obs["split"].eq("train_ctrl").to_numpy()
        expected = obs.is_clean_control.to_numpy() & obs.analysis_eligible.to_numpy() & obs.mouse_id.ne(MOUSE).to_numpy()
        assert np.array_equal(train, expected)
        assert not obs.is_targeting_guide.to_numpy()[train].any()
        assert (obs.min_dist_to_targeting_cell_um.to_numpy()[train] > 80).all()
        mouse = obs.mouse_id.astype(str).to_numpy()[train].astype(str)
        dataset = ad.io.sparse_dataset(source["layers/denoised"])
        expression = np.empty((int(train.sum()), len(panel)), dtype=np.float32)
        filled = 0
        for start in range(0, len(obs), 1024):
            block = slice(start, start + 1024)
            keep = train[block]
            if keep.any():
                values = dataset[block, :][keep][:, columns].toarray()
                expression[filled:filled + len(values)] = values
                filled += len(values)
        assert filled == len(expression) == 96300
    assert np.isfinite(expression).all() and (expression >= 0).all()
    assert set(mouse) == {"GSM8449354", "GSM9659884"}

    packet = out / "t10_denoised_training_panel.npz"
    np.savez_compressed(
        packet, expression=expression, mouse=mouse, gene_names=np.asarray(panel, dtype=str),
        sources=usable.source.to_numpy(dtype=str), targets=usable.target.to_numpy(dtype=str),
        ligand_receptor=np.asarray(panel.isin(lr)), all_loci=np.asarray(loci, dtype=str),
    )
    audit = {
        "purpose": "Restricted-panel Colab fit for covered perturbations. The full T10 gate is blocked by absent Lrrk2 outgoing edges.",
        "heldout_mouse": MOUSE, "fit_mice": sorted(set(mouse)), "n_train_cells": len(expression),
        "n_genes": len(panel), "expression_layer": "denoised", "uses_edited_expression": False,
        "input_sha256": hashlib.sha256(packet.read_bytes()).hexdigest(),
        "locus_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "prior_sha256": hashlib.sha256(prior_path.read_bytes()).hexdigest(),
        "covered_loci": sorted(set(usable.source)),
        "lrrk2_downstream_gate_possible": bool(usable.source.eq("Lrrk2").any()),
    }
    (out / "t10_input_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
