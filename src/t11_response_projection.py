"""Fit and select a low-rank decoded-response correction on clean controls."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from src.phase2_graphs import make_graph_pack
from src.phase2_runtime import save_json
from src.phase3_math import spectral_bases
from src.t11_cpu_data import CpuT11Data
from src.t11_models import MODELS, MOUSE, T11Model, read_inputs, sha256, vanilla_source

RANKS = (1, 2, 4, 8, 16)
STRENGTHS = (0.25, 0.5, 0.75, 1.)
MIN_MEDIAN_RMS = 0.70
MIN_COSINE = 0.85
TARGET_CENTERED_MACRO_RATIO = 0.90


def project_response(response, basis, strength):
    return response - strength * ((response @ basis) @ basis.T)


def sample_challenges(data, ids, feature_ids, size, seed):
    """Choose one observed clean neighbor and one detected target per receiver."""
    rng = np.random.default_rng(seed)
    negative = ((data.obs.guide_umi_count == 0) & ~data.obs.is_perturbed).to_numpy()
    graph = data.clean_mean.graph
    expression = data.x.matrix[:, feature_ids].tocsr()
    candidates = rng.permutation(ids[negative[ids]])
    receiver, sender, feature, dose = [], [], [], []
    for root in candidates:
        neighbors = graph.indices[graph.indptr[root]:graph.indptr[root + 1]]
        neighbors = neighbors[(neighbors != root) & negative[neighbors]]
        eligible = neighbors[np.diff(expression.indptr)[neighbors] > 0]
        if not len(eligible):
            continue
        neighbor = rng.choice(eligible)
        position = rng.integers(expression.indptr[neighbor], expression.indptr[neighbor + 1])
        receiver.append(root)
        sender.append(neighbor)
        feature.append(feature_ids[expression.indices[position]])
        dose.append(expression.data[position])
        if len(receiver) == size:
            break
    if len(receiver) != size:
        raise ValueError(f"Only {len(receiver)} eligible receivers for {size} challenges.")
    receiver, sender, feature = (np.asarray(values, dtype=np.int64) for values in (receiver, sender, feature))
    dose = np.asarray(dose, dtype=np.float32)
    assert data.clean[receiver].all() and data.clean[sender].all() and (dose > 0).all()
    assert set(sender).issubset(ids)
    return receiver, sender, feature, dose


def challenge_batches(data, challenge, macro, model, batch_size):
    receiver, sender, feature, dose = challenge
    pack = None
    if model.kind == "cellina_gat":
        eligibility = np.zeros(len(data.obs), dtype=bool)
        eligibility[data.train if np.isin(receiver, data.train).all() else data.val] = True
        assert eligibility[sender].all()
        pack = make_graph_pack(data.graph, receiver, eligibility)
    for start in range(0, len(receiver), batch_size):
        rows = np.arange(start, min(start + batch_size, len(receiver)))
        roots = receiver[rows]
        target = torch.from_numpy(feature[rows])
        if pack is None:
            observed = data.clean_mean[roots]
            changed = observed.clone()
            degree = np.diff(data.clean_mean.graph.indptr)[roots]
            changed[np.arange(len(rows)), target] -= torch.from_numpy(dose[rows] / degree.astype(np.float32))
            changed.clamp_min_(0)
            counts = data.count_features[roots]
            wt = model.base.encode(counts, observed)
            cf = model.base.encode(counts, changed)
        else:
            nodes, edges, batch, _ = data.graph_batch(pack, rows, seed_first=True)
            focal = nodes == torch.from_numpy(sender[rows])[batch]
            assert int(focal.sum()) == len(rows) and not focal[:len(rows)].any()
            columns = target[batch[focal]]
            expressed = torch.expm1(data.x[nodes])
            counts = data.count_features[nodes]
            wt = model.base.encode(counts, expressed, edges, len(rows))
            expressed[focal, columns] = 0.
            counts[focal, columns] = 0.
            cf = model.base.encode(counts, expressed, edges, len(rows))
        response = model.readout(cf, data.library[roots], macro[roots]) - model.readout(
            wt, data.library[roots], macro[roots],
        )
        assert torch.isfinite(response).all()
        yield rows, response


def calibration_design(data, challenge, macro):
    receiver, _, feature, _ = challenge
    labels = data.obs.iloc[receiver][["section_id", "cell_type"]].astype(str)
    labels["feature"] = feature
    design = macro[receiver].numpy().astype(np.float64)
    for rows in labels.groupby(["section_id", "cell_type", "feature"]).indices.values():
        design[rows] -= design[rows].mean(0)
    gram = design.T @ design
    return np.linalg.solve(gram + np.eye(design.shape[1]) * (0.01 * len(design)), design.T).astype(np.float32)


def response_basis(coefficients):
    covariance = coefficients.astype(np.float64)
    u, s, _ = np.linalg.svd(covariance, full_matrices=False)
    keep = min(max(RANKS), int((s > s[0] * 1e-6).sum()))
    if not keep:
        raise RuntimeError("The clean training challenges yielded no fitted macro response.")
    return torch.from_numpy((covariance.T @ u[:, :keep] / s[:keep]).astype(np.float32))


def validation_rows(probe, original_energy, projection_energy, coefficients, projected_coefficients):
    """Evaluate each projection without materializing a receiver-by-gene matrix."""
    all_macro = np.square(coefficients).sum()
    intercept = np.square(coefficients[0]).sum()
    explained = np.square(projected_coefficients)
    live = original_energy > 1e-12
    if not live.any():
        raise RuntimeError("Validation produced no nonzero clean-control response.")
    total = original_energy.sum()
    base_centered = (all_macro - intercept) / (total - intercept)
    rows = []
    for rank in (0, *(k for k in RANKS if k <= projection_energy.shape[1])):
        for weight in STRENGTHS if rank else (0.,):
            scale = 2 * weight - weight**2
            captured = projection_energy[:, :rank].sum(1)
            remaining = np.maximum(original_energy - scale * captured, 0)
            corrected_total = remaining.sum()
            corrected_macro = all_macro - scale * explained[:, :rank].sum()
            corrected_intercept = intercept - scale * explained[0, :rank].sum()
            raw = corrected_macro / max(corrected_total, 1e-12)
            centered = (corrected_macro - corrected_intercept) / max(corrected_total - corrected_intercept, 1e-12)
            median_rms = np.median(np.sqrt(remaining[live] / original_energy[live]))
            dot = original_energy - weight * captured
            cosine = dot.sum() / max(np.sqrt(total * corrected_total), 1e-12)
            paired_cosine = dot[live] / np.maximum(np.sqrt(original_energy[live] * remaining[live]), 1e-12)
            eligible = (rank > 0 and centered < base_centered
                        and median_rms >= MIN_MEDIAN_RMS and cosine >= MIN_COSINE)
            rows.append({
                "probe": probe, "rank": rank, "strength": weight, "macro_fraction": raw,
                "centered_macro_fraction": centered, "median_paired_rms_ratio": median_rms,
                "response_cosine": cosine, "median_paired_response_cosine": np.median(paired_cosine),
                "nonzero_receivers": int(live.sum()), "eligible": bool(eligible),
                "met_ten_percent_target": bool(rank > 0 and centered <= TARGET_CENTERED_MACRO_RATIO * base_centered),
            })
    return rows


@torch.inference_mode()
def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    data = CpuT11Data(MOUSE)
    macro, _, _ = read_inputs(args.inputs, data)
    approved = json.loads(Path("outputs/primary_evaluation_loci.json").read_text())["high_loci"]
    features = pd.Index(data.genes[data.full_indices])
    feature_ids = features.get_indexer(approved)
    assert (feature_ids >= 0).all()
    train = sample_challenges(data, data.train, feature_ids, args.train_size, 3411)
    val = sample_challenges(data, data.val, feature_ids, args.val_size, 3412)
    train_mouse = data.obs.mouse_id.iloc[train[0]].astype(str)
    assert train_mouse.nunique() == 2
    assert data.obs.section_id.iloc[val[0]].nunique() == 1
    out = args.output / args.model
    out.mkdir(exist_ok=True)
    print(f"{args.model}: fitted statistics on {len(train[0])} train challenges; {len(val[0])} val challenges", flush=True)
    vanilla_path, checkpoint = vanilla_source(args.model, args.reference_dir)
    np.testing.assert_array_equal(checkpoint["full_gene_indices"], data.full_indices)
    model = T11Model(checkpoint).eval()
    del checkpoint
    design = calibration_design(data, train, macro)
    regression = np.zeros((design.shape[0], len(data.genes)), dtype=np.float32)
    for rows, response in challenge_batches(data, train, macro, model, args.batch_size):
        regression += design[:, rows] @ response.numpy()
    basis = response_basis(regression)

    with h5py.File("data/processed/phase3_input.h5", "r") as source:
        xy = source["xy_um"][:][val[0]]
    regions = data.obs.anatomical_region.astype(str).to_numpy()[val[0]]
    q, _, bands = spectral_bases(xy, regions)
    q = q[:, :bands["macro"][1]]
    observed = np.zeros(len(val[0]), dtype=np.float64)
    projected = np.zeros((len(val[0]), basis.shape[1]), dtype=np.float64)
    coefficients = np.zeros((q.shape[1], len(data.genes)), dtype=np.float64)
    projected_coefficients = np.zeros((q.shape[1], basis.shape[1]), dtype=np.float64)
    for rows, response in challenge_batches(data, val, macro, model, args.batch_size):
        reduced = (response @ basis).numpy().astype(np.float64)
        response = response.numpy().astype(np.float64)
        coefficients += q[rows].T @ response
        projected_coefficients += q[rows].T @ reduced
        observed[rows] = np.einsum("ij,ij->i", response, response)
        projected[rows] = reduced**2
    table = pd.DataFrame(validation_rows("single_gene_clean_neighbor", observed, projected, coefficients,
                                         projected_coefficients))
    table.insert(0, "model", args.model)
    table.to_csv(out / "validation.csv", index=False)
    eligible = table.loc[table.eligible].sort_values(
        ["centered_macro_fraction", "median_paired_rms_ratio", "rank", "strength"],
        ascending=[True, False, True, True],
    )
    choice, projection_sha = None, None
    if not eligible.empty:
        choice = eligible.iloc[0].to_dict()
        rank = int(choice["rank"])
        projection_path = out / "projection.npz"
        np.savez_compressed(projection_path, basis=basis[:, :rank].numpy(), strength=choice["strength"],
                            model=args.model, vanilla_sha256=sha256(vanilla_path), genes=data.genes)
        projection_sha = sha256(projection_path)
    audit = {
        "model": args.model, "selected": choice, "baseline": table.iloc[0].to_dict(),
        "projection_sha256": projection_sha,
        "input_sha256": sha256(args.inputs),
        "training": {"n": len(train[0]), "seed": 3411, "mouse_counts": train_mouse.value_counts().to_dict()},
        "validation": {"n": len(val[0]), "seed": 3412, "mouse": MOUSE,
                       "target_counts": pd.Series(features[val[2]]).value_counts().to_dict()},
        "selection": {"require_lower_centered_macro_fraction": True,
                      "non_gating_target_centered_macro_ratio": TARGET_CENTERED_MACRO_RATIO,
                      "min_median_paired_rms_ratio": MIN_MEDIAN_RMS, "min_cosine": MIN_COSINE},
        "method": "Train-only ridge of decoded response on 32 macro components, centered within section, receiver subtype and target; SVD of fitted coefficients.",
        "coordinate_use": "RFF validation diagnostic only; projection fit uses the frozen graph basis.",
        "empirical_perturbation_outcomes_used": False,
        "original_t11_gate_changed": False,
    }
    save_json(out / "validation_audit.json", audit)
    print(json.dumps(audit, default=lambda x: x.item(), indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--inputs", type=Path, default=Path("t11_mouse2_inputs.npz"))
    parser.add_argument("--reference-dir", type=Path, default=Path("outputs/phase4_colab/refspatialvae_mouse2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-size", type=int, default=4096)
    parser.add_argument("--val-size", type=int, default=3072)
    parser.add_argument("--batch-size", type=int, default=64)
    run(parser.parse_args())
