"""Compute exact cross-cell Jacobian enrichment for the trained SPAC-seq models."""
import argparse
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch

from src.phase2_graphs import make_graph_pack
from src.phase3_jacobian import cross_cell_factors
from src.phase3_math import exact_column_mass
from src.spac_indomain import MODELS, SpacPanel, file_sha, make_model


ROOT = Path("outputs/spac_replication/gpu_indomain")
MASKS = ("lr_mask", "ligand_mask", "receptor_mask", "strict_intracellular_mask")


def feature_masks(genes):
    with h5py.File("data/processed/phase2_input.h5", "r") as source:
        reference = ad.io.read_elem(source["genes_all"]).astype(str)
    loc = pd.Index(reference).get_indexer(genes)
    if (loc < 0).any():
        raise ValueError("Missing gene in pinned ligand/receptor reference")
    with h5py.File("data/processed/phase3_input.h5", "r") as source:
        masks = {name: source[name][:][loc].astype(bool) for name in MASKS}
    if masks["lr_mask"].sum() != 1117 or (masks["lr_mask"] & masks["strict_intracellular_mask"]).any():
        raise ValueError("The pinned 2,787-feature LR panel has changed")
    return masks


def choose_edges(panel, size):
    allowed = panel.clean & panel.negative & (panel.mice == panel.heldout)
    universe = np.flatnonzero(allowed)
    nearby = panel.neighbors[universe]
    candidates = universe[((nearby >= 0) & allowed[np.maximum(nearby, 0)]).any(axis=1)]
    rng = np.random.default_rng(9822)
    receivers = np.sort(rng.choice(candidates, size, replace=False))
    neighbors = panel.neighbors[receivers]
    senders = np.asarray([rng.choice(row[(row >= 0) & allowed[np.maximum(row, 0)]]) for row in neighbors])
    if not allowed[np.r_[receivers, senders]].all() or (receivers == senders).any():
        raise ValueError("Jacobian endpoints must be distinct clean guide-negative held-out cells")
    return receivers, senders, allowed


def edge_masses(panel, model, receivers, senders, allowed):
    if model.kind == "cellina_gat":
        pack = make_graph_pack(panel.graph, receivers, allowed)
    else:
        matrix = panel.graph[receivers].copy()
        matrix.data *= allowed[matrix.indices]
        matrix.eliminate_zeros()
        degree = np.diff(matrix.indptr)
        matrix.data /= np.repeat(degree, degree)
        average = (matrix @ panel.lognorm).tocsr()
    chunks = []
    for offset in range(0, len(receivers), 4):
        rows = np.arange(offset, min(offset + 4, len(receivers)))
        receiver = receivers[rows]
        sender = senders[rows]
        library = panel.library[receiver]
        if model.kind == "cellina_gat":
            nodes, edges, batch, root_index = panel.graph_batch(pack, rows, seed_first=True)
            hits = nodes == torch.as_tensor(sender, device=panel.device)[batch]
            eligible = torch.bincount(batch[hits], minlength=len(rows))
            if not eligible.eq(1).all():
                raise ValueError("Cannot locate the designated sender once per receiver graph")
            positions = torch.nonzero(hits).ravel()
            positions = positions[torch.argsort(batch[positions])]
            node_ids = nodes.cpu().numpy()
            first, second = cross_cell_factors(
                model, panel.tensor(panel.counts, node_ids), panel.tensor(panel.lognorm, node_ids),
                edges, batch, root_index, positions, library,
            )
        else:
            index = torch.arange(len(rows), device=panel.device)
            first, second = cross_cell_factors(
                model, panel.tensor(panel.counts, receiver), panel.tensor(panel.lognorm, sender),
                None, None, index, index, library, panel.tensor(average, rows),
                torch.as_tensor(degree[rows], dtype=torch.float32, device=panel.device),
            )
        total_library = torch.as_tensor(panel.full_library[receiver], device=panel.device)
        first *= (library / total_library)[:, None, None]
        masses = exact_column_mass(first, second).double().cpu().numpy()
        if not np.isfinite(masses).all():
            raise FloatingPointError("Nonfinite Jacobian mass")
        chunks.append(masses)
    return np.vstack(chunks)


def enrichment(mass, mask, n_permutations=10000):
    if not np.isfinite(mass).all() or mass.sum() <= 0:
        raise ValueError("Cannot normalize empty or nonfinite Jacobian mass")
    rate = mask.mean()
    fraction = mass[mask].sum() / mass.sum()
    hits = 0
    rng = np.random.default_rng(9071)
    for offset in range(0, n_permutations, 200):
        count = min(200, n_permutations - offset)
        random_set = np.argpartition(rng.random((count, len(mass))), mask.sum() - 1,
                                     axis=1)[:, :mask.sum()]
        hits += np.count_nonzero(mass[random_set].sum(1) >= mass[mask].sum())
    return {"lr_mass_fraction": fraction, "lr_base_rate": rate, "lr_enrichment": fraction / rate,
            "permutation_p_upper": (hits + 1) / (n_permutations + 1),
            "n_permutations": n_permutations}


def run(input_dir, results, output, n_edges):
    torch.set_num_threads(4)
    panel = SpacPanel(input_dir, "M003", "cpu", training=False)
    receivers, senders, allowed = choose_edges(panel, n_edges)
    masks = feature_masks(panel.genes)
    expected_inputs = {name: file_sha(input_dir / name) for name in
                       ("panel_input.h5ad", "panel_geometry.npz", "cohort_manifest.npz")}
    summary, features = [], []
    for kind in MODELS:
        directory = results / "M003" / kind
        checkpoint = directory / "best.pt"
        audit = json.loads((directory / "audit.json").read_text())
        prediction = json.loads((directory / "prediction_audit.json").read_text())
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        identity = saved["identity"]
        if (audit["pilot"] or not all(audit["validation_gate"].values())
                or prediction["checkpoint_sha256"] != file_sha(checkpoint)
                or identity["inputs"] != expected_inputs
                or (identity["model"], identity["heldout"]) != (kind, "M003")):
            raise ValueError(f"Checkpoint failed provenance checks for {kind}")
        model, _ = make_model(kind, panel)
        model.load_state_dict(saved["model"])
        masses = edge_masses(panel, model.eval().requires_grad_(False), receivers, senders, allowed)
        totals = masses.sum(0)
        statistics = enrichment(totals, masks["lr_mask"])
        summary.append({"model": kind, "mouse": "M003", "n_edges": n_edges,
                        "n_features": len(totals), "n_lr": int(masks["lr_mask"].sum()),
                        "total_mass": totals.sum(), **statistics,
                        "intracellular_mass_fraction": totals[masks["strict_intracellular_mask"]].sum() / totals.sum(),
                        "checkpoint_sha256": prediction["checkpoint_sha256"]})
        features.append(pd.DataFrame({"model": kind, "gene": panel.genes, "mass": totals, **masks}))
        print(f"{kind}: {n_edges} exact edge Jacobians, enrichment {statistics['lr_enrichment']:.3f}",
              flush=True)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(output / "t09_indomain_jacobian.csv", index=False)
    pd.concat(features, ignore_index=True).to_csv(output / "t09_indomain_jacobian_genes.csv", index=False)
    pd.DataFrame({"receiver": panel.source_rows[receivers], "sender": panel.source_rows[senders]}).to_csv(
        output / "t09_indomain_edge_sample.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observational", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "mit_engaging" / "analysis")
    parser.add_argument("--edges", type=int, default=96)
    args = parser.parse_args()
    if args.edges < 1:
        parser.error("Request at least one clean edge")
    run(args.input_dir, args.observational, args.out, args.edges)


if __name__ == "__main__":
    main()
