"""Run paired hard-zero and Oracle-Cis interventions on the sealed SPAC-seq rings."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.stage_spac_gpu_scoring import score
from src.phase2_runtime import save_json, seed_all
from src.spac_indomain import MODELS, MICE, SpacPanel, make_model, file_sha


def sender_profiles(panel, centers, controls, lr_mask):
    controls_flat = controls.ravel()
    control_linear = torch.expm1(panel.tensor(panel.lognorm, controls_flat))
    wildtype = control_linear.reshape(len(centers), controls.shape[1], -1).mean(1)
    guides = panel.guides[centers]
    target = pd.Index(panel.genes).get_indexer(guides)
    edited = target >= 0
    if not (edited | (guides == "non_targeting_control")).all():
        raise ValueError(f"Unmodeled guide labels: {sorted(set(guides[~edited]))}")
    target_index = torch.as_tensor(target, device=wildtype.device)
    gene_index = torch.arange(len(panel.genes), device=wildtype.device)
    hard_zero = wildtype.masked_fill(target_index[:, None] == gene_index, 0.)
    observed = torch.expm1(panel.tensor(panel.lognorm, centers))
    # Gather a mean per stratum instead of broadcasting a one-dimensional
    # value through CUDA's advanced-index assignment.
    membership = np.zeros(len(centers), dtype=np.int64)
    means = [torch.zeros_like(wildtype[0])]
    strata = pd.DataFrame({"locus": guides, "type": panel.types[centers]})
    for indices in strata.groupby(["locus", "type"], observed=True).indices.values():
        if edited[indices[0]]:
            membership[indices] = len(means)
            rows = torch.as_tensor(indices, dtype=torch.long, device=wildtype.device)
            means.append(observed.index_select(0, rows).mean(dim=0))
    membership = torch.as_tensor(membership, device=wildtype.device)
    full = torch.where(membership[:, None] > 0,
                       torch.stack(means).index_select(0, membership), wildtype)
    secretome = torch.where(lr_mask, full, wildtype)
    return {"wildtype": torch.log1p(wildtype), "hard_zero": torch.log1p(hard_zero),
            "oracle_full": torch.log1p(full), "oracle_secretome": torch.log1p(secretome)}


@torch.inference_mode()
def predict(panel, model, lr_mask, centers, controls, batch_size):
    profiles = sender_profiles(panel, centers, controls, lr_mask)
    rings = panel.neighbors[centers]
    valid = (rings >= 0) & panel.negative[np.maximum(rings, 0)]
    receivers = rings[valid]
    sizes = valid.sum(axis=1)
    if (sizes < 5).any():
        raise ValueError("Missing eligible case receivers")
    center_index = np.repeat(np.arange(len(centers)), sizes)
    gat = model.kind == "cellina_gat"
    if gat:
        from src.phase2_graphs import make_graph_pack

        pack = make_graph_pack(panel.graph, receivers, panel.negative, centers[center_index])
    else:
        neighbors = panel.graph[receivers].copy()
        neighbors.data *= panel.negative[neighbors.indices]
        neighbors.eliminate_zeros()
        baseline = (neighbors @ panel.lognorm).tocsr()
        degree = np.diff(neighbors.indptr)
        connected = (panel.neighbors[receivers] == centers[center_index, None]).any(axis=1)
    keepers = {name: np.zeros((len(centers), len(panel.genes)), dtype=np.float64)
               for name in profiles if name != "wildtype"}
    for offset in range(0, len(receivers), batch_size):
        rows = np.arange(offset, min(offset + batch_size, len(receivers)))
        group = center_index[rows]
        roots = receivers[rows]
        library = panel.library[roots]
        full_library = torch.as_tensor(panel.full_library[roots], device=panel.device)
        groups = torch.as_tensor(group, device=panel.device)
        if gat:
            nodes, edges, batch, _ = panel.graph_batch(pack, rows, seed_first=True)
            focal = (nodes == torch.as_tensor(centers[group], device=panel.device)[batch])[:, None]
            source = groups.index_select(0, batch)
            node_ids = nodes.cpu().numpy()
            counts = panel.tensor(panel.counts, node_ids).masked_fill(focal, 0)
            original = panel.tensor(panel.lognorm, node_ids)

            def estimate(state):
                value = torch.where(focal, state.index_select(0, source), original)
                latent = model.encode(counts, torch.expm1(value), edges, len(rows))
                corrected = model.decode(latent, library, deterministic=True)
                return corrected["px_rate"].float() * (10000 / full_library[:, None])
        else:
            counts = panel.tensor(panel.counts, roots)
            sums = panel.tensor(baseline, rows)
            linked = torch.as_tensor(connected[rows, None], device=panel.device)
            denominator = torch.as_tensor(np.maximum(degree[rows] + connected[rows], 1),
                                          device=panel.device, dtype=torch.float32)[:, None]

            def estimate(state):
                latent = model.encode(counts, (sums + state.index_select(0, groups) * linked) / denominator)
                corrected = model.decode(latent, library, deterministic=True)
                return corrected["px_rate"].float() * (10000 / full_library[:, None])
        factual = estimate(profiles["wildtype"])
        for name, total in keepers.items():
            if torch.equal(profiles[name].index_select(0, groups),
                           profiles["wildtype"].index_select(0, groups)):
                continue
            delta = (estimate(profiles[name]) - factual).cpu().numpy()
            np.add.at(total, group, delta)
    return {name: (total / sizes[:, None]).astype(np.float32) for name, total in keepers.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--heldout", required=True, choices=MICE)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--lr-panel", required=True, type=Path)
    args = parser.parse_args()
    seed_all()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one GPU in the Slurm allocation")
    panel = SpacPanel(args.input_dir, args.heldout, "cuda", training=False)
    folder = args.out_dir / "training" / args.heldout / args.model
    checkpoint = folder / "best.pt"
    import json

    audit = json.loads((folder / "audit.json").read_text())
    if not all(audit["validation_gate"].values()) or audit["pilot"]:
        raise RuntimeError("A passing full-training checkpoint is required")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    identity = state["identity"]
    if (identity["heldout"], identity["model"]) != (args.heldout, args.model):
        raise ValueError("Checkpoint fold or model mismatch")
    if audit["validation"] != state["record"]:
        raise ValueError("Training audit does not match the loaded checkpoint")
    for name, expected in identity["inputs"].items():
        if file_sha(args.input_dir / name) != expected:
            raise ValueError(f"Checkpoint input checksum mismatch for {name}")
    model, _ = make_model(args.model, panel)
    model.load_state_dict(state["model"])
    model.eval()
    with np.load(args.lr_panel, allow_pickle=False) as resource:
        np.testing.assert_array_equal(resource["genes"], panel.genes)
        mask = torch.as_tensor(resource["lr_mask"], device=panel.device, dtype=torch.bool)
    select = panel.mice[panel.centers] == args.heldout
    centers = panel.centers[select]
    predictions = predict(panel, model, mask, centers, panel.controls[select],
                          batch_size=32 if args.model == "cellina_gat" else 96)
    original_centers = panel.source_rows[centers]
    with np.load(args.input_dir / "scoring_contract.npz", allow_pickle=False) as contract:
        frames = [score(contract, original_centers, panel.genes, delta, "delta").assign(
            model=args.model, intervention=name, uses_edited_sender_rna=name.startswith("oracle"))
                  for name, delta in predictions.items()]
    np.savez_compressed(folder / "ring_predictions.npz", centers=original_centers, genes=panel.genes,
                        **predictions)
    pd.concat(frames, ignore_index=True).to_csv(folder / "benchmark.csv", index=False)
    save_json(folder / "prediction_audit.json", {
        "model": args.model, "heldout": args.heldout, "matched_centers": len(centers),
        "checkpoint_sha256": file_sha(checkpoint), "lr_panel_genes": int(mask.sum()),
        "contrast": "counterfactual versus wild-type-profile substitution on the same case ring",
        "wildtype": "mean of the ten matched control profiles in linear CP10k",
        "oracle": "held-out mean edited profile within guide and published cell type",
        "score_units": "paired receiver mean changes in full-library CP10k",
    })


if __name__ == "__main__":
    main()
