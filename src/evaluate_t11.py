"""Score vanilla and macro-conditioned counterfactuals with the same frozen inputs."""
import argparse
import json
from time import perf_counter
from math import prod
from pathlib import Path
from uuid import uuid4

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch

from src.ceiling_data import PoolData
from src.phase2_interventions import sender_states
from src.phase2_runtime import FrozenData, deadline_check, save_json
from src.phase3_runtime import SpectralAccumulator
from src.t06_score_benchmark import score_correlation
from src.t10_cis_pilot import COVERED_LOCI, METHOD, pilot_sender_states
from src.t11_models import MODELS, MOUSE, PENALTIES, T11Model, read_inputs, sha256, trial_name, vanilla_source
from src.trans_pools import GLIAL_TYPES, NEURONAL_TYPES, PSEUDOCOUNT, RECEIVER_POOLS, systema

METHODS = ("hard_zero", METHOD)


def choose_trial(directory, diagnostic_penalty=None):
    weights = PENALTIES if diagnostic_penalty is None else (diagnostic_penalty,)
    trials = [directory / trial_name(value) for value in weights]
    audits = [json.loads((trial / "audit.json").read_text()) for trial in trials]
    eligible = [(trial, audit) for trial, audit in zip(trials, audits) if audit["eligible"]]
    if not eligible:
        raise RuntimeError(f"No lambda passed the clean reconstruction check: {directory}")
    return min(eligible, key=lambda item: (item[1]["best"]["val_loss"], item[1]["identity"]["lambda_orth"]))


def pooled_profile(values, control, weights, groups, n_loci):
    profiles = []
    for index in range(n_loci):
        keep = groups == index
        assert keep.any()
        predicted = np.maximum(control[keep] + values[keep], 0)
        a = np.average(predicted, axis=0, weights=weights[keep])
        b = np.average(control[keep], axis=0, weights=weights[keep])
        profiles.append(np.log2((a + PSEUDOCOUNT) / (b + PSEUDOCOUNT)))
    return np.stack(profiles)


def pooled_profile_batched(values, row_ids, counts, controls, weights, groups, n_loci):
    """Apply the same per-center clipping and weighting without full dense copies."""
    profiles = []
    for group in range(n_loci):
        selected = np.flatnonzero(groups == group)
        assert len(selected)
        case = np.zeros(controls.shape[1], dtype=np.float64)
        control = np.zeros_like(case)
        for start in range(0, len(selected), 32):
            batch = selected[start:start + 32]
            expected = controls[batch].toarray().astype(np.float32)
            delta = values[row_ids[batch]].cpu().numpy() / counts[batch, None]
            w = weights[batch]
            case += w @ np.maximum(expected + delta, 0)
            control += w @ expected
        total = weights[selected].sum()
        profiles.append(np.log2((case / total + PSEUDOCOUNT) / (control / total + PSEUDOCOUNT)))
    return np.stack(profiles)


class DiskBuffers:
    def __init__(self, folder):
        self.folder = folder
        self.files = []
        folder.mkdir()

    def __call__(self, shape, dtype):
        if not prod(shape):
            return torch.zeros(shape, dtype=dtype)
        path = self.folder / f"{len(self.files)}.bin"
        self.files.append(path)
        return torch.from_file(str(path), shared=True, size=prod(shape), dtype=dtype).reshape(shape)

    def clean(self):
        for file in self.files:
            file.unlink(missing_ok=True)
        self.folder.rmdir()


def score(data, model_name, centers, selected, counts, sums, broad_loci=()):
    outputs = Path("outputs")
    manifest = json.loads((outputs / "primary_evaluation_loci.json").read_text())
    approved = {row["locus"]: row for row in manifest["primary_evaluation"]}
    ceilings = pd.read_csv(outputs / "phase1_split_half_ceiling.csv").set_index("locus")
    panels = pd.read_csv(outputs / "t03_discovery_gene_panels.csv")
    genes = pd.Index(data.genes)
    rows, profiles = [], {}
    with h5py.File(outputs / "phase1_center_trans_profiles.h5") as source:
        np.testing.assert_array_equal(genes, ad.io.read_elem(source["genes"]).astype(str))
        np.testing.assert_array_equal(centers, source["All/centers"][:])
        loci = ad.io.read_elem(source["loci"]).astype(str)
        ntc = list(loci).index("safe_harbour_ntc")
        targets = np.flatnonzero(loci != "safe_harbour_ntc")
        center_index = pd.Index(centers[selected])
        for pool_index, pool in enumerate(RECEIVER_POOLS):
            ground = PoolData(source, pool, loci)
            observed, locus_counts, _ = ground.aggregate(np.flatnonzero(ground.group_mouse == MOUSE))
            assert (locus_counts > 0).all()
            truth = systema(observed, targets, ntc)
            keep = ground.mouse == MOUSE
            rows_at_pool = center_index.get_indexer(ground.centers[keep])
            assert (rows_at_pool >= 0).all()
            denominators = counts[pool_index, rows_at_pool].astype(np.float32)
            assert (denominators > 0).all()
            control = ground.control[keep]
            if data.device.type != "cpu":
                control = control.toarray().astype(np.float32)
            for (variant, method), values in sums.items():
                if data.device.type == "cpu":
                    raw = pooled_profile_batched(values[pool_index], rows_at_pool, denominators, control,
                                                ground.weights[keep], ground.locus[keep], len(loci))
                else:
                    means = values[pool_index, rows_at_pool].cpu().numpy() / denominators[:, None]
                    raw = pooled_profile(means, control, ground.weights[keep], ground.locus[keep], len(loci))
                profiles[f"{variant}/{method}/{pool}"] = raw.astype(np.float32)
                centered = systema(raw, targets, ntc)
                for position in targets:
                    locus = loci[position]
                    if approved.get(locus, {}).get("receiver_pool", "All") != pool:
                        continue
                    settings = panels[(panels.locus == locus) & (panels.receiver_pool == pool)]
                    assert len(settings)
                    correlations = []
                    for panel in settings.itertuples():
                        ids = genes.get_indexer(panel.genes.split(";"))
                        assert (ids >= 0).all()
                        weights = np.asarray(json.loads(panel.gene_weights))
                        correlations.append(score_correlation(truth[position, ids], centered[position, ids], weights)[0])
                    rho = float(np.mean(correlations))
                    ceiling = approved.get(locus, {}).get("r_ceil_full", ceilings.loc[locus, "r_ceil_full"])
                    rows.append({
                        "model": model_name, "variant": variant, "intervention": method, "locus": locus,
                        "heldout_mouse": MOUSE, "receiver_pool": pool, "n_centers": int(locus_counts[position]),
                        "scope": "primary_high" if locus in approved else "supplementary_only",
                        "directed_tcis_supported": locus in COVERED_LOCI,
                        **({"broad_tcis_supported": locus in broad_loci} if broad_loci else {}),
                        "spearman_de_weighted": rho, "r_ceil_full": ceiling,
                        "ceiling_normalized_score": rho / ceiling if ceiling > 0 else np.nan,
                    })
    table = pd.DataFrame(rows)
    assert len(table) == len(sums) * len(targets)
    return table, {"genes": data.genes, "loci": loci, **profiles}


def evaluation_output(args):
    if args.cpu_audit:
        root = args.cpu_audit / "small_ring_null" if args.small_ring_null else args.cpu_audit
        return root / args.model
    if args.response_projection:
        return args.response_projection.parent / "benchmark"
    return (args.diagnostic_output or args.run_dir) / args.model


@torch.inference_mode()
def run(args, buffers=None):
    started = perf_counter()
    out = evaluation_output(args)
    if args.device == "cpu":
        from src.t11_cpu_data import CpuT11Data
        data = CpuT11Data(MOUSE)
    else:
        data = FrozenData(MOUSE, training=False)
    macro, _, _ = read_inputs(args.inputs, data)
    vanilla_path, vanilla = vanilla_source(args.model, args.reference_dir)
    np.testing.assert_array_equal(vanilla["full_gene_indices"], data.full_indices)
    models = {"vanilla": T11Model(vanilla)}
    projection, strength = None, None
    if args.response_projection:
        from src.t11_response_projection import project_response

        selection = json.loads(args.response_projection.with_name("validation_audit.json").read_text())
        projection_sha = sha256(args.response_projection)
        assert selection["model"] == args.model and selection["selected"]["eligible"]
        assert selection["projection_sha256"] == projection_sha
        assert selection["input_sha256"] == sha256(args.inputs)
        with np.load(args.response_projection, allow_pickle=False) as saved:
            assert saved["vanilla_sha256"].item() == sha256(vanilla_path)
            assert saved["model"].item() == args.model
            np.testing.assert_array_equal(saved["genes"], data.genes)
            basis = saved["basis"]
            strength = float(saved["strength"])
        assert basis.ndim == 2 and basis.shape[0] == len(data.genes) and basis.shape[1] > 0
        assert np.isfinite(basis).all() and 0 < strength <= 1
        assert (basis.shape[1], strength) == (selection["selected"]["rank"], selection["selected"]["strength"])
        np.testing.assert_allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-5)
        projection = torch.as_tensor(basis, device=data.device)
        checkpoint_audit = {
            "checkpoint_sha256": sha256(vanilla_path),
            "projection_sha256": projection_sha,
            "checkpoint_selection": "vanilla backbone with clean-control-selected decoded-response projection",
            "rank": projection.shape[1], "strength": strength,
            "scope": "exploratory replay on the previously evaluated mouse; original T11 gate unchanged",
        }
    else:
        trial, train_audit = choose_trial(args.run_dir / args.model, args.diagnostic_penalty)
        assert train_audit["identity"]["vanilla_sha256"] == sha256(vanilla_path)
        assert train_audit["identity"]["input_sha256"] == sha256(args.inputs)
        trained = torch.load(trial / "best.pt", map_location="cpu", weights_only=False)
        assert trained["identity"] == train_audit["identity"] and trained["validation"] == train_audit["best"]
        models["deconfounded"] = T11Model(vanilla, n_macro=macro.shape[1])
        models["deconfounded"].load_state_dict(trained["state_dict"], strict=True)
        del trained
        checkpoint_audit = {
            "selected_trial": trial.name, "selected_validation": train_audit["best"],
            "checkpoint_sha256": sha256(trial / "best.pt"),
            "checkpoint_selection": (
                "lowest full validation NLL among eligible trials" if args.diagnostic_penalty is None
                else "fixed penalty for post-hoc diagnostic, subject to clean validation eligibility"
            ),
        }
    for model in models.values():
        model.to(data.device).eval()
    del vanilla

    with np.load("data/processed/phase2_graphs/evaluation.npz") as saved:
        pack = {key: saved[key] for key in saved.files}
    centers, controls, labels = pack["centers"], pack["controls"], pack["center_labels"].astype(str)
    receiver = pack["roots"]
    case = pack["case_index"]
    mouse = data.obs.mouse_id.astype(str).to_numpy()
    case_mask = mouse[centers] == MOUSE
    small_loci = ()
    if args.small_ring_null:
        original = pd.read_csv(args.cpu_audit / "t08_center_null.csv")
        small_loci = original.loc[original.primary & (original.macro_rank == original.n_centers - 1), "locus"].unique()
        assert len(small_loci)
        case_mask &= np.isin(labels, small_loci)
    selected = np.flatnonzero(case_mask)
    local = np.full(len(centers), -1, dtype=np.int64)
    local[selected] = np.arange(len(selected))
    rows = np.flatnonzero(local[case] >= 0)
    with np.load(f"outputs/phase2_baselines/{MOUSE}.npz") as params:
        wt, sender_library, states, _, _ = sender_states(data, centers, controls, labels, params)
    tcis, sender_audit = pilot_sender_states(data, labels, wt, args.fit_dir)
    supported = torch.as_tensor(np.isin(labels, list(COVERED_LOCI)), device=data.device)
    states = {"hard_zero": states["hard_zero"],
              METHOD: torch.where(supported[:, None], tcis[METHOD], states["hard_zero"])}
    methods = METHODS
    broad_loci = ()
    if args.cpu_audit:
        from src.center_spectral_null import center_null, geometry
        from src.t10_broad_cis import METHOD as BROAD, broad_sender_states

        if args.small_ring_null:
            methods = (METHOD,)
        else:
            weights = pd.read_csv(args.cpu_audit / "t10_broad_ridge.csv")
            states[BROAD], sender_audit = broad_sender_states(data, centers, labels, wt, states["hard_zero"],
                                                              args.fit_dir, weights)
            broad_loci = sender_audit["fitted_loci"]
            methods = (*METHODS, BROAD)
    types = data.obs.cell_type.astype(str).to_numpy()[receiver]
    masks = (np.ones(len(receiver), bool), np.isin(types, list(NEURONAL_TYPES)),
             np.isin(types, list(GLIAL_TYPES)))
    counts = np.stack([np.bincount(local[case[rows[mask[rows]]]], minlength=len(selected)) for mask in masks])
    variants = [*models, "response_projection"] if projection is not None else list(models)
    keys = [(variant, method) for variant in variants for method in methods]
    allocate = buffers or (lambda shape, dtype: torch.zeros(shape, device=data.device, dtype=dtype))
    sums = {key: allocate((3, len(selected), len(data.genes)), torch.float32) for key in keys}
    spectral = None if args.cpu_audit else SpectralAccumulator(
        len(receiver), len(data.genes), device=data.device, buffer=buffers,
    )

    mean_model = args.model != "cellina_gat"
    if mean_model:
        negative = ((data.obs.guide_umi_count == 0) & ~data.obs.is_perturbed & data.obs.analysis_eligible).to_numpy()
        unique, lookup = np.unique(receiver, return_inverse=True)
        graph = data.graph[unique].tocoo()
        keep = negative[graph.col]
        if args.device == "cpu":
            from src.t11_cpu_data import SparseRows
            operator = type(data.graph)((np.ones(int(keep.sum()), dtype=np.float32),
                                         (graph.row[keep], graph.col[keep])), shape=graph.shape)
            neighbor_sum = SparseRows(operator @ data.x.matrix)
        else:
            index = torch.as_tensor(np.stack([graph.row[keep], graph.col[keep]]), device=data.device)
            weights = torch.ones(int(keep.sum()), device=data.device)
            operator = torch.sparse_coo_tensor(index, weights, graph.shape).coalesce()
            neighbor_sum = torch.sparse.mm(operator, data.x)
        degree = np.bincount(graph.row[keep], minlength=len(unique))
        connected = np.asarray(data.graph[receiver, centers[case]]).ravel() > 0

    forward_start = perf_counter()
    for start in range(0, len(rows), args.batch_size):
        deadline_check()
        picked = rows[start:start + args.batch_size]
        case_ids = torch.as_tensor(case[picked], device=data.device)
        pool_local = torch.as_tensor(local[case[picked]], device=data.device)
        rid = receiver[picked]
        b = macro[rid]
        library = data.library[rid]
        if mean_model:
            edge_found = torch.as_tensor(connected[picked], device=data.device)
            denom = (torch.as_tensor(degree[lookup[picked]], device=data.device) + edge_found).clamp_min(1)
            baseline_sum = neighbor_sum[lookup[picked]]

            def encode(model, profile):
                avg = (baseline_sum + torch.log1p(profile[case_ids]) * edge_found[:, None]) / denom[:, None]
                return model.base.encode(data.count_features[rid], avg)
        else:
            nodes, edges, batch, _ = data.graph_batch(pack, picked, seed_first=True)
            node_case = case_ids[batch]
            focal = nodes == torch.as_tensor(centers, device=data.device)[node_case]
            focal_case = node_case[focal]
            initial_x = data.x[nodes]
            initial_count = data.count_features[nodes]

            def encode(model, profile):
                x = initial_x.clone()
                count = initial_count.clone()
                x[focal] = torch.log1p(profile[focal_case])
                count[focal] = profile[focal_case] * sender_library[focal_case, None] / 10000.
                return model.base.encode(count, torch.expm1(x), edges, len(picked))

        for variant, model in models.items():
            factual = model.readout(encode(model, wt), library, b)
            hard_response = None
            for method in methods:
                if args.cpu_audit and hard_response is not None and torch.equal(
                    states[method][case_ids], states["hard_zero"][case_ids],
                ):
                    value = hard_response
                else:
                    value = model.readout(encode(model, states[method]), library, b) - factual
                    value[~torch.any(states[method][case_ids] != wt[case_ids], dim=1)] = 0.
                if method == "hard_zero":
                    hard_response = value
                assert torch.isfinite(value).all()
                responses = {variant: value}
                if projection is not None:
                    responses["response_projection"] = project_response(value, projection, strength)
                for name, response in responses.items():
                    if spectral is not None:
                        spectral.add(name, method, picked, response)
                    for pool_index, mask in enumerate(masks):
                        include = torch.as_tensor(mask[picked], device=data.device)
                        sums[name, method][pool_index].index_add_(0, pool_local[include], response[include])
        if start % (10 * args.batch_size) == 0:
            print(f"{args.model}: {min(start + len(picked),len(rows))}/{len(rows)} receiver instances", flush=True)

    forward_seconds = perf_counter() - forward_start
    if spectral is not None:
        spectral.finish(out / "spectral.csv")
    del spectral
    if args.cpu_audit:
        xy, groups = geometry()
        records = []
        for locus, (pool, locus_rows) in groups.items():
            if args.small_ring_null and locus not in small_loci:
                continue
            cases, ring_counts = np.unique(case[locus_rows], return_counts=True)
            pos = local[cases]
            pool_id = RECEIVER_POOLS.index(pool)
            assert (pos >= 0).all()
            np.testing.assert_array_equal(counts[pool_id, pos], ring_counts)
            for (variant, method), values in sums.items():
                response = values[pool_id, pos].numpy() / ring_counts[:, None].astype(np.float32)
                records.append({"model": args.model, "variant": variant, "intervention": method, "locus": locus,
                                "receiver_pool": pool, **center_null(
                                    response, xy[centers[cases]], cap=4 if args.small_ring_null else None,
                                )})
        pd.DataFrame(records).to_csv(out / "center_spectral.csv", index=False)
        if args.small_ring_null:
            return
    table, profiles = score(data, args.model, centers, selected, counts, sums, broad_loci)
    table.to_csv(out / "scores.csv", index=False)
    np.savez_compressed(out / "pooled_predictions.npz", **profiles)
    save_json(out / "evaluation_audit.json", {
        "model": args.model, **checkpoint_audit, "n_centers": len(selected),
        "n_receiver_instances": len(rows), "tcis": sender_audit, "raw_coordinates_used_by_model": False,
        "spectral": "center-level ring-mean permutation null" if args.cpu_audit else "same receiver-level RFF basis and energy ratios as T08",
        "forward_seconds": forward_seconds,
        "elapsed_seconds": perf_counter() - started,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--fit-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--diagnostic-penalty", type=float, choices=PENALTIES)
    parser.add_argument("--diagnostic-output", type=Path)
    parser.add_argument("--response-projection", type=Path)
    parser.add_argument("--cpu-audit", type=Path, help="Separate CPU-only broad T_cis and center-level RFF audit directory")
    parser.add_argument("--small-ring-null", action="store_true",
                        help="Audit only saturated primary loci using the first four macro directions")
    args = parser.parse_args()
    if ((args.diagnostic_penalty is None) != (args.diagnostic_output is None)
            or (args.diagnostic_output is not None and args.diagnostic_output.resolve() == args.run_dir.resolve())):
        parser.error("Diagnostics require a fixed penalty and a separate output directory.")
    if args.response_projection and args.diagnostic_output:
        parser.error("Choose either a fixed-penalty diagnostic or a decoded-response projection.")
    if args.cpu_audit and (args.device != "cpu" or args.response_projection or args.diagnostic_output
                           or args.cpu_audit.resolve() == args.run_dir.resolve()):
        parser.error("The center-level audit requires CPU and a separate audit directory.")
    if args.small_ring_null and not args.cpu_audit:
        parser.error("The rank-capped sensitivity requires --cpu-audit.")
    output = evaluation_output(args)
    output.mkdir(parents=True, exist_ok=True)
    buffers = DiskBuffers(output / f".eval_{uuid4().hex}") if args.device == "cpu" else None
    try:
        run(args, buffers)
    finally:
        if buffers is not None:
            buffers.clean()
