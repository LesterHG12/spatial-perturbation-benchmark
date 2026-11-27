"""Run the native CONCERT SPAC-seq model with the same held-out center rings."""
import argparse
import logging
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd
import torch

from scripts.stage_spac_gpu_scoring import score
from src.phase2_runtime import save_json, seed_all
from src.spac_indomain import MICE, SpacPanel, file_sha

UPSTREAM = Path(__file__).resolve().parents[1] / "external/CONCERT/models/concert_benchmark"
sys.path.insert(0, str(UPSTREAM))
from concert_spac import CONCERT
from spatial_graph import SpatialGraph


def rings(panel, roots):
    neighbors = panel.neighbors[roots]
    keep = (neighbors >= 0) & panel.negative[np.maximum(neighbors, 0)]
    sizes = keep.sum(1)
    if (sizes == 0).any():
        raise ValueError("A sealed CONCERT ring has no guide-negative receivers")
    return neighbors[keep], np.repeat(np.arange(len(roots)), sizes), sizes


def positions(xy, rows, roots):
    """Express distance and orientation within a ring in units of 100 micrometers."""
    return ((xy[rows] - xy[roots]) / 100.).astype(np.float32)


def graph(codes, distance, device):
    """Attach the designated edited emitter only, keeping duplicate ring contexts separate."""
    emit = codes > 0
    as_tensor = lambda array, dtype: torch.as_tensor(array, dtype=dtype, device=device)
    return SpatialGraph(
        as_tensor(np.empty((len(codes), 0)), torch.long),
        as_tensor(np.empty((len(codes), 0)), torch.float32),
        as_tensor(np.r_[0, np.cumsum(emit)], torch.long),
        as_tensor(np.flatnonzero(emit), torch.long),
        as_tensor(distance[emit], torch.float32),
        as_tensor(codes[emit], torch.long),
    )


def native_model(attributes, genes, n_conditions, device):
    return CONCERT(
        encoder_dim=256, GP_dim=2, Normal_dim=8, cell_atts=attributes, num_genes=genes,
        n_batch=n_conditions, encoder_layers=(128, 64), decoder_layers=(128,), noise=.1,
        encoder_dropout=.1, decoder_dropout=0., shared_dispersion=False,
        fixed_inducing_points=True, initial_inducing_points=np.zeros((1, 2)),
        fixed_gp_params=True, kernel_scale=np.ones((n_conditions, 2)), multi_kernel_mode=False,
        mask_cutoff=np.ones(len(attributes), dtype=np.float32), N_train=len(attributes),
        KL_loss=.025, dynamicVAE=False, init_beta=10., min_beta=5., max_beta=25.,
        dtype=torch.float32, device=device, use_expr_encoder=True, use_basal_encoder_only=True,
        basal_field="rff", basal_coord_scale=1., use_f_pert=True, fpert_field="gp_pp",
        fpert_coord_scale=1., fpert_svgp_inducing=16, fpert_svgp_ls_init=.25,
        fpert_ls_min=.15, fpert_ls_max=.9, use_niche_film=True, use_pert_gate=True,
        spatial_basal_only=True, use_paracrine=True, beta_warmup_epochs=20,
        free_bits=.5, gp_free_bits=1.,
    ).to(device)


def training_arrays(panel, xy, evaluation, guide_index):
    source_centers = panel.centers[~evaluation]
    rng = np.random.default_rng(42)
    controls = panel.controls[~evaluation]
    sampled_controls = controls[np.arange(len(controls)), rng.integers(controls.shape[1], size=len(controls))]
    receivers, receiver_groups, _ = rings(panel, source_centers)
    control_receivers, control_groups, _ = rings(panel, sampled_controls)
    rows = np.r_[source_centers, receivers, control_receivers]
    ring_roots = np.r_[source_centers, source_centers[receiver_groups], sampled_controls[control_groups]]
    if (panel.mice[rows] == panel.heldout).any():
        raise ValueError("The held-out mouse appeared in CONCERT training")
    code = guide_index.get_indexer(panel.guides[source_centers]) + 1
    if set(code) != set(range(len(guide_index) + 1)):
        raise ValueError("A guide was absent from the two training mice")
    intrinsic = np.r_[code, np.zeros(len(rows) - len(code), dtype=int)]
    attributes = np.column_stack((np.zeros(len(rows), dtype=int), intrinsic))
    emitter = np.r_[np.zeros(len(source_centers), dtype=int), code[receiver_groups],
                    np.zeros(len(control_receivers), dtype=int)]
    has_guide = np.r_[np.ones(len(source_centers)), np.zeros(len(rows) - len(source_centers))]
    coords = positions(xy, rows, ring_roots)
    log = panel.lognorm[rows].toarray()
    raw = panel.counts[rows].toarray().astype(np.float32)
    offset = (panel.full_library[rows] / 10000.).astype(np.float32)
    return coords, log, raw, offset, attributes, emitter, has_guide.astype(np.float32)


@torch.inference_mode()
def predict_receivers(model, panel, xy, evaluation, guide_index):
    centers, controls = panel.centers[evaluation], panel.controls[evaluation]
    receivers, groups, counts = rings(panel, centers)
    coordinates = positions(xy, receivers, centers[groups])
    codes = guide_index.get_indexer(panel.guides[centers]) + 1
    # Use matched guide-negative donor RNA for the basal encoder. Test receiver
    # RNA is an outcome in this benchmark and stays outside the model input.
    donor_log = np.empty((len(receivers), len(panel.genes)), dtype=np.float32)
    for group in range(len(centers)):
        rows = np.flatnonzero(groups == group)
        donor, _, _ = rings(panel, controls[group])
        linear = np.expm1(panel.lognorm[donor].toarray())
        for subtype in np.unique(panel.types[receivers[rows]]):
            local = rows[panel.types[receivers[rows]] == subtype]
            matched = panel.types[donor] == subtype
            mean = linear[matched].mean(0) if matched.any() else linear.mean(0)
            donor_log[local] = np.log1p(mean)
    attributes = np.zeros((len(receivers), 2), dtype=np.int64)
    batch = np.eye(len(guide_index) + 1, dtype=np.float32)[attributes[:, 1]]
    kwargs = dict(X=np.column_stack((coordinates, batch)),
                  sample_index=np.arange(len(receivers)), cell_atts=attributes,
                  n_samples=4, batch_size=512, Y=donor_log)
    model.attach_graph(None)
    torch.manual_seed(442)
    factual, _ = model.counterfactualPrediction(**kwargs)
    model.attach_graph(graph(codes[groups], np.linalg.norm(coordinates[:, :2], axis=1), panel.device))
    torch.manual_seed(442)
    edited, _ = model.counterfactualPrediction(**kwargs)
    delta = edited - factual
    if not np.isfinite(delta).all() or np.max(np.abs(delta[codes[groups] == 0]), initial=0.) > 1e-5:
        raise ValueError("Nonfinite CONCERT predictions or nonzero NTC intervention")
    total = np.zeros((len(centers), len(panel.genes)), dtype=np.float64)
    np.add.at(total, groups, delta)
    return panel.source_rows[centers], (total / counts[:, None]).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--heldout", choices=MICE, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("At least one epoch is required")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    seed_all()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one GPU in the Slurm allocation")
    output = args.out_dir / ("pilot" if args.pilot else "training") / args.heldout / "concert"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, output)


def run(args, output):
    panel = SpacPanel(args.input_dir, args.heldout, "cuda", training=False)
    with h5py.File(args.input_dir / "panel_input.h5ad", "r") as handle:
        xy = handle["obsm/spatial"][:]
    evaluation = panel.mice[panel.centers] == args.heldout
    guide_index = pd.Index(sorted(set(panel.guides[panel.centers]) - {"non_targeting_control"}))
    coords, log, raw, offset, attributes, emitter, guides = training_arrays(panel, xy, evaluation, guide_index)
    model = native_model(attributes, len(panel.genes), len(guide_index) + 1, "cuda")
    model.attach_graph(graph(emitter, np.linalg.norm(coords[:, :2], axis=1), panel.device))
    checkpoint = output / "best.pt"
    print(f"CONCERT {args.heldout}: {len(raw):,} training ring contexts, {int(evaluation.sum())} test centers",
          flush=True)
    batch = np.eye(len(guide_index) + 1, dtype=np.float32)[attributes[:, 1]]
    model.train_model(pos=np.column_stack((coords, batch)), batch=batch, ncounts=log, raw_counts=raw,
                      size_factors=offset, has_guide=guides, is_real_KO=(attributes[:, 1] > 0),
                      batch_size=512, train_size=1.0, maxiter=args.epochs, report_every=1,
                      model_weights=str(checkpoint), print_kernel_scale=False)
    centers, predictions = predict_receivers(model, panel, xy, evaluation, guide_index)
    save_json(output / "audit.json", {
        "model": "native CONCERT SPAC-seq with native paracrine head",
        "regime": "seen perturbation, unseen mouse", "heldout": args.heldout,
        "training_mice": [mouse for mouse in MICE if mouse != args.heldout],
        "n_training_ring_contexts": len(raw), "n_matched_centers": len(centers),
        "training_controls": "one seeded selection from ten matched control rings per training center",
        "coordinates": "receiver minus center, in units of 100 micrometers",
        "conditioning": "mean of subtype-matched guide-negative donors from all ten matched control rings",
        "fitting": "fixed epoch count on the two training mice, no held-out outcomes used",
        "checkpoint_sha256": file_sha(checkpoint), "upstream_sha256": file_sha(UPSTREAM / "concert_spac.py"),
        "n_epochs": args.epochs, "pilot": args.pilot,
    })
    if not args.pilot:
        with np.load(args.input_dir / "scoring_contract.npz", allow_pickle=False) as contract:
            scores = score(contract, centers, panel.genes, predictions, "delta").assign(
                model="concert", intervention="supervised_seen_perturbation_unseen_mouse")
        scores.to_csv(output / "benchmark.csv", index=False)
        np.savez_compressed(output / "ring_predictions.npz", centers=centers,
                            genes=panel.genes, predictions=predictions)


if __name__ == "__main__":
    main()
