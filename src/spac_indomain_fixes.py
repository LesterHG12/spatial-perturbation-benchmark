"""Score SPAC-seq T10–T12 from imported observational checkpoints."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

# Scanpy imports cache-enabled Numba kernels from system packages.
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(".cache/numba").resolve()))

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from scripts.stage_spac_gpu_scoring import score
from src.analyze_spac_indomain import METRICS, load_run
from src.center_spectral_null import center_null
from src.phase2_graphs import make_graph_pack
from src.phase2_runtime import save_json, seed_all
from src.phase3_math import exact_column_mass
from src.predict_spac_indomain import predict, sender_profiles
from src.spac_indomain import MODELS, SpacPanel, file_sha, make_model
from src.spac_indomain_cis import REGULONS, apply_cis, fit_cis, fit_identifiability, validate_cis
from src.spac_indomain_jacobian import ROOT, choose_edges, feature_masks
from src.spac_indomain_lr import SpacLR, fit_lr
from src.spac_indomain_macro import build_basis, fit_macro, local_twins
from src.spac_spectral_followup import diagnostic

ENGAGING = ROOT / "mit_engaging"
ARCHIVE = ENGAGING / "imported_full_results/spac-indomain/results/training"
ANALYSIS = ENGAGING / "analysis"
OUTPUT = ENGAGING / "ablation"
HELDOUT = "M003"
STAGES = {
    "hard_zero": "0_Vanilla", "tcis": "1_Plus_T_cis", "t11_tcis": "2_Plus_T11_Macro_Deconfounding",
    "t12a_tcis": "3_Plus_T12a_LR_Mask", "t12b_tcis": "3_Plus_T12b_Biophysical_LR",
    "oracle_full": "4_Oracle_Cis_Full", "oracle_secretome": "4_Oracle_Cis_Secretome",
    "supervised_seen_perturbation_unseen_mouse": "Supervised_CONCERT",
    "t04_baseline": "T04_Expression_Only_Null",
}


class Neighborhood:
    def __init__(self, panel, roots, allowed, focal=None):
        if not allowed[roots].all() or (focal is not None and allowed[focal].any()):
            raise ValueError("Sender and receiver eligibility in the paired graph is inconsistent")
        self.panel, self.roots, self.focal = panel, roots, focal
        self.allowed = allowed
        self.graph = panel.graph[roots].copy()
        self.graph.data *= allowed[self.graph.indices]
        self.graph.eliminate_zeros()
        self.linked = (np.zeros(len(roots), dtype=bool) if focal is None else
                       (panel.neighbors[roots] == focal[:, None]).any(1))
        self.sums = (self.graph @ panel.lognorm).tocsr()
        self.degree = np.maximum(np.diff(self.graph.indptr) + self.linked, 1)
        self.pack = None

    def native_inputs(self, model, rows, gate=None):
        panel = self.panel
        roots = self.roots[rows]
        if model.kind != "cellina_gat":
            count = panel.tensor(panel.counts, roots)
            spatial = panel.tensor(self.sums, rows)
            linked = torch.as_tensor(self.linked[rows, None], device=panel.device)
            degree = torch.as_tensor(self.degree[rows, None], device=panel.device)

            def encode(profile=None, masked=False):
                value = spatial if profile is None else spatial + profile * linked
                value = value / degree
                return model.encode(count, value * gate if masked else value)

            return encode
        if self.pack is None:
            self.pack = make_graph_pack(panel.graph, self.roots, self.allowed, self.focal)
        nodes, edges, batch, _ = panel.graph_batch(self.pack, rows, seed_first=True)
        genes = panel.tensor(panel.lognorm, nodes.cpu().numpy()).expm1_()
        counts = panel.tensor(panel.counts, nodes.cpu().numpy())
        if self.focal is None:
            hits = torch.zeros(len(nodes), dtype=torch.bool, device=panel.device)
        else:
            target = torch.as_tensor(self.focal[rows], device=panel.device)
            hits = nodes == target[batch]
            counts.masked_fill_(hits[:, None], 0.)
        positions = torch.nonzero(hits).ravel()
        sample = batch[positions]
        gate_by_node = gate[batch] if gate is not None else None

        def encode(profile=None, masked=False):
            x = genes
            if profile is not None:
                x = genes.index_copy(0, positions, profile[sample].expm1())
            if masked:
                x = x * gate_by_node
            return model.encode(counts, x, edges, len(roots))

        return encode


@torch.no_grad()
def cached_features(context, model, basis, batch):
    z, s = [], []
    for start in range(0, len(context.roots), batch):
        rows = np.arange(start, min(start + batch, len(context.roots)))
        latent = context.native_inputs(model, rows)()
        z.append(latent["qzm"])
        s.append(latent["qsm"])
    panel, roots = context.panel, context.roots
    return torch.cat(z), torch.cat(s), basis[roots], panel.library[roots], panel.tensor(panel.counts, roots)


@torch.no_grad()
def evaluate(context, model, head, adapter, lr, xy, basis, profiles, group, sizes, batch_size):
    original_arms = ("hard_zero", "oracle_full", "oracle_secretome")
    names = (*original_arms, "tcis", "t11_hard_zero", "t11_tcis", "t12a_hard_zero", "t12a_tcis",
             "t12a_oracle_full", "t12b_tcis")
    totals = {name: np.zeros((len(sizes), profiles["wildtype"].shape[1]), dtype=np.float64) for name in names}
    for start in range(0, len(group), batch_size):
        rows = np.arange(start, min(start + batch_size, len(group)))
        subset = group[rows]
        roots = context.roots[rows]
        library = context.panel.library[roots]
        normalize = torch.as_tensor(10000. / context.panel.full_library[roots], device=library.device)[:, None]
        gate = lr.channel_gate[context.panel.domains[roots]]
        encode = context.native_inputs(model, rows, gate)
        macro = basis[roots]
        latent = {name: encode(profiles[name][subset]) for name in ("wildtype", *original_arms, "tcis")}
        masked = {name: encode(profiles[name][subset], masked=True)
                  for name in ("wildtype", "hard_zero", "tcis", "oracle_full")}
        terms = lr.terms(context, rows, xy)
        learned = {name: adapter(*lr.substitute(terms, profiles[name][subset]), len(rows))
                   for name in ("wildtype", "tcis")}

        def vanilla(name):
            return model.decode(latent[name], library, deterministic=True)["px_rate"]

        def conditioned(states, name, spatial=None):
            state = states[name]
            spatial = state["qsm"] if spatial is None else spatial
            return head.decode(model, state["qzm"], spatial, macro, library)["px_rate"]

        baseline = vanilla("wildtype") * normalize
        macro_baseline = conditioned(latent, "wildtype")
        mask_baseline = conditioned(masked, "wildtype")
        lr_baseline = conditioned(latent, "wildtype", learned["wildtype"])
        for name in (*original_arms, "tcis"):
            np.add.at(totals[name], subset, (vanilla(name) * normalize - baseline).cpu().numpy())
        changes = {"t11_hard_zero": conditioned(latent, "hard_zero") - macro_baseline,
                   "t11_tcis": conditioned(latent, "tcis") - macro_baseline,
                   "t12b_tcis": conditioned(latent, "tcis", learned["tcis"]) - lr_baseline}
        changes.update((f"t12a_{name}", conditioned(masked, name) - mask_baseline)
                       for name in ("hard_zero", "tcis", "oracle_full"))
        for name, change in changes.items():
            delta = (change * normalize).cpu().numpy()
            np.add.at(totals[name], subset, delta)
        if start == 0 or start // batch_size % 25 == 0:
            print(f"{model.kind}: {start + len(rows):,}/{len(group):,} receiver instances", flush=True)
    return {name: (delta / sizes[:, None]).astype(np.float32) for name, delta in totals.items()}


def load_checkpoint(panel, folder, kind, input_dir, sealed_digests):
    audit = json.loads((folder / "audit.json").read_text())
    if not all(audit["validation_gate"].values()) or audit["pilot"]:
        raise ValueError("T10–T12 require a verified full-training checkpoint")
    checkpoint = folder / "best.pt"
    digest = file_sha(checkpoint)
    if digest != sealed_digests[f"{HELDOUT}/{kind}"]["checkpoint_sha256"]:
        raise ValueError("Imported checkpoint has changed")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    identity = saved["identity"]
    if ((identity["model"], identity["heldout"]) != (kind, HELDOUT) or audit["validation"] != saved["record"]
            or any(file_sha(input_dir / name) != expected for name, expected in identity["inputs"].items())):
        raise ValueError("Imported checkpoint no longer matches the sealed panel and fold")
    model, _ = make_model(kind, panel)
    model.load_state_dict(saved["model"], strict=True)
    return model.eval().requires_grad_(False), digest


def audit_lr_jacobians(panel, model, head, adapter, lr, xy, basis, lr_mask):
    receivers, senders, eligible = choose_edges(panel, 12)
    if np.intersect1d(receivers, senders).size:
        raise ValueError("LR Jacobian sender and receiver trial indices overlap")
    allowed = eligible.copy()
    allowed[senders] = False
    context = Neighborhood(panel, receivers, allowed, senders)
    rows = np.arange(len(receivers))
    library = panel.library[receivers]
    macro = basis[receivers]
    encode = context.native_inputs(model, rows, lr.channel_gate[panel.domains[receivers]])
    terms = lr.terms(context, rows, xy)
    expression = panel.tensor(panel.lognorm, senders).expm1().requires_grad_(True)
    masked = encode(expression.log1p(), masked=True)
    s = {"t12a": masked["qsm"], "t12b": adapter(*lr.substitute(terms, expression.log1p()), len(rows))}
    z = masked["qzm"].detach()
    normalize = torch.as_tensor(10000 / panel.full_library[receivers], device=panel.device)[:, None]
    result = []
    for variant, latent in s.items():
        b = torch.stack([torch.autograd.grad(latent[:, j].sum(), expression, retain_graph=True)[0]
                         for j in range(latent.shape[1])], dim=1)

        def decode(spatial):
            return head.decode(model, z, spatial, macro, library)["px_rate"] * normalize

        a = []
        for j in range(latent.shape[1]):
            tangent = torch.zeros_like(latent)
            tangent[:, j] = 1.
            a.append(torch.autograd.functional.jvp(decode, latent.detach(), tangent)[1])
        masses = exact_column_mass(torch.stack(a, dim=-1), b).sum(0).double().cpu().numpy()
        total = float(masses.sum())
        fraction = float(masses[lr_mask].sum() / total) if total > 0 else None
        if fraction is None or not np.isfinite(fraction) or fraction <= .90:
            raise ValueError(f"{model.kind} {variant} failed LR Jacobian support check")
        result.append({"variant": variant, "n_clean_val_edges": len(rows), "lr_mass_fraction": fraction,
                       "total_frobenius_mass_squared": total, "passes_90_percent_routing_gate": True})
    return result


def cohort_baselines(input_dir):
    """Composition and mean-only predictors have identical factual/counterfactual inputs."""
    models = ("global_mean", "receiver_type_mean", "systema_pan_centroid", "linear_ncem")
    with np.load(input_dir / "cohort_manifest.npz", allow_pickle=False) as manifest:
        centers = manifest["centers"][manifest["mouse"] == HELDOUT]
        genes = manifest["genes"]
    with np.load(input_dir / "scoring_contract.npz", allow_pickle=False) as contract:
        result = score(contract, centers, genes, np.zeros((len(centers), len(genes))), "delta")
    return pd.concat([result.assign(model=kind, intervention="t04_baseline") for kind in models], ignore_index=True)


def scoring(out, core, identification, input_dir=ROOT):
    scored = pd.concat([pd.read_csv(out / name / "metrics.csv") for name in MODELS], ignore_index=True)
    combined = pd.concat([core.loc[core.model.eq("concert")], cohort_baselines(input_dir), scored], ignore_index=True)
    combined["stage"] = combined.intervention.map(STAGES)
    combined["pct_ceiling_recovered"] = 100 * combined.ceiling_normalized_score
    combined.to_csv(out / "all_intervention_metrics.csv", index=False)
    ladder = combined.dropna(subset=["stage"])
    ladder.to_csv(out / "spac_indomain_ablation_ladder.csv", index=False)
    summary = ladder.groupby(["heldout_mouse", "model", "stage", "intervention"], as_index=False).agg(
        n_loci=("locus", "size"), **{metric: (metric, "mean") for metric in (*METRICS, "pct_ceiling_recovered")})
    if not summary.n_loci.eq(34).all():
        raise ValueError("A final stage is missing one or more of the sealed high-tier loci")
    if ladder.duplicated(["heldout_mouse", "model", "intervention", "locus"]).any():
        raise ValueError("Duplicate locus/model/intervention scores")
    summary.to_csv(out / "spac_indomain_ablation_summary.csv", index=False)
    spectral = pd.concat([pd.read_csv(out / name / "t11_macro_excess.csv") for name in MODELS])
    residual = spectral.pivot(index="model", columns="intervention", values="macro_excess").reset_index()
    for left, right in (("hard_zero", "t11_hard_zero"), ("tcis", "t11_tcis")):
        reduction = 1 - residual[right] / residual[left].where(residual[left] > 0)
        residual[f"{left}_excess_fraction_removed"] = reduction
        residual[f"{left}_passes_50_percent_reduction"] = reduction.ge(.5).astype("boolean").where(reduction.notna())
    residual.to_csv(out / "t11_macro_summary.csv", index=False)
    lr = []
    for model in MODELS:
        audit = json.loads((out / model / "audit.json").read_text())
        lr.extend(dict(model=model, **row) for row in audit["t12_lr_jacobian"])
    pd.DataFrame(lr).to_csv(out / "t12_lr_routing_summary.csv", index=False)

    base = combined.query("heldout_mouse == @HELDOUT and model in @MODELS and intervention in ['hard_zero', 'oracle_full']")
    means = base.groupby(["locus", "intervention"])[list(METRICS)].mean().unstack()
    correlations = []
    source = identification.set_index("locus")
    for metric in METRICS:
        source[f"naive_{metric}"] = means[metric, "hard_zero"]
        source[f"oracle_gap_{metric}"] = means[metric, "oracle_full"] - means[metric, "hard_zero"]
        for endpoint in ("naive", "oracle_gap"):
            for predictor in ("I_g", "I_g_regulon_sensitivity"):
                pair = source[[predictor, f"{endpoint}_{metric}"]].dropna()
                stat = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
                correlations.append((predictor, endpoint, metric, len(pair), stat.statistic, stat.pvalue))
    source.reset_index().to_csv(out / "spac_identifiability.csv", index=False)
    pd.DataFrame(correlations, columns=["predictor", "endpoint", "metric", "n_loci", "spearman", "nominal_p"]).to_csv(
        out / "spac_identifiability_correlations.csv", index=False)
    return summary


def run(args):
    start = perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    panel = SpacPanel(args.input_dir, HELDOUT, args.device, training=False)
    if len(panel.train) != 74567 or len(panel.val) != 76652:
        raise ValueError("Clean-control cohort differs from the base observational benchmark")
    with h5py.File(args.input_dir / "panel_input.h5ad", "r") as source:
        xy = source["obsm/spatial"][:].astype(np.float64)
    with np.load(args.input_dir / "cohort_manifest.npz", allow_pickle=False) as manifest:
        test = manifest["mouse"] == HELDOUT
        high = manifest["high_scored"][test]
    centers, controls = panel.centers[test], panel.controls[test]
    labels, original = panel.guides[centers], panel.source_rows[centers]
    masks = feature_masks(panel.genes)
    lr = SpacLR(panel, masks)
    lr.pairs.to_csv(args.out / "t12_supported_pairs.csv", index=False)
    profiles = sender_profiles(panel, centers, controls, torch.as_tensor(masks["lr_mask"], device=panel.device))
    loci = np.unique(panel.guides[panel.centers])
    loci = loci[loci != "non_targeting_control"]
    edges, strata = fit_cis(panel, loci)
    profiles["tcis"], used = apply_cis(panel, centers, profiles, edges, strata)
    control = labels == "non_targeting_control"
    if not torch.equal(profiles["tcis"][control], profiles["wildtype"][control]):
        raise ValueError("T10 altered the NTC profiles")
    edges.to_csv(args.out / "t10_cis_edges.csv", index=False)
    strata.to_csv(args.out / "t10_cis_training_support.csv", index=False)
    used.to_csv(args.out / "t10_cis_evaluation_support.csv", index=False)
    validate_cis(panel, centers, profiles, profiles["tcis"], edges).to_csv(args.out / "t10_cis_validation.csv", index=False)
    basis, field = build_basis(panel, xy)
    rng = np.random.default_rng(881)
    ids = np.sort(rng.choice(panel.train, args.train_examples, replace=False))
    validation = np.sort(rng.choice(panel.val, args.validation_examples, replace=False))
    train = Neighborhood(panel, ids, np.isin(np.arange(len(panel.mice)), panel.train))
    val = Neighborhood(panel, validation, np.isin(np.arange(len(panel.mice)), panel.val))
    candidates = panel.neighbors[centers]
    valid = (candidates >= 0) & panel.negative[np.maximum(candidates, 0)]
    sizes = valid.sum(1)
    group = np.repeat(np.arange(len(centers)), sizes)
    if (sizes < 5).any() or len(centers) != 226 or high.sum() != 162:
        raise ValueError("Evaluation receiver selection differs from the sealed M003 benchmark")
    evaluation = Neighborhood(panel, candidates[valid], panel.negative, centers[group])
    abundance = np.asarray(panel.lognorm[ids][:, masks["ligand_mask"]].sum(1)).ravel()
    twins = local_twins(xy[ids], panel.mice[ids], panel.types[ids], abundance)
    seals = json.loads((ENGAGING / "results_import_audit.json").read_text())["runs"]
    with np.load(args.input_dir / "scoring_contract.npz", allow_pickle=False) as contract:
        for kind in args.models:
            clock = perf_counter()
            torch.manual_seed(42)
            target = args.out / kind
            target.mkdir(exist_ok=True)
            folder = args.archive / HELDOUT / kind
            model, checkpoint = load_checkpoint(panel, folder, kind, args.input_dir, seals)
            print(f"Loaded the verified {kind} checkpoint and started clean-control feature caching", flush=True)
            batch = 24 if kind == "cellina_gat" else 96
            train_features = cached_features(train, model, basis, batch)
            validation_features = cached_features(val, model, basis, batch)
            head, macro_audit = fit_macro(model, train_features, validation_features, twins)
            adapter, lr_audit = fit_lr(train, lr, xy, train_features[1])
            jacobians = audit_lr_jacobians(panel, model, head, adapter, lr, xy, basis, masks["lr_mask"])
            del train_features, validation_features
            prediction = evaluate(evaluation, model, head, adapter, lr, xy, basis, profiles, group, sizes, batch)
            pinned_lr = torch.as_tensor(masks["lr_mask"], device=panel.device)
            comparison = np.linspace(0, len(centers) - 1, 24, dtype=int)
            reference = predict(panel, model, pinned_lr, centers[comparison], controls[comparison], batch)["hard_zero"]
            np.testing.assert_allclose(prediction["hard_zero"][comparison], reference, atol=.0003, rtol=.005)
            archived = load_run(folder, kind, HELDOUT, original, panel.genes)
            replay = {}
            for arm, prior in archived.items():
                after = prediction[arm]
                delta = after - prior
                cpu_scores = score(contract, original, panel.genes, after, "delta")
                engaging_scores = score(contract, original, panel.genes, prior, "delta")
                score_change = (cpu_scores[list(METRICS)] - engaging_scores[list(METRICS)]).mean()
                replay[arm] = {"relative_l2": np.linalg.norm(delta) / max(1e-12, np.linalg.norm(prior)),
                               "max_abs_delta_cp10k": np.max(np.abs(delta)),
                               "mean_score_delta": score_change.to_dict()}
            np.savez_compressed(target / "predictions.npz", centers=original, genes=panel.genes, **prediction)
            scores = [score(contract, original, panel.genes, values, "delta").assign(model=kind, intervention=arm)
                      for arm, values in prediction.items()]
            pd.concat(scores, ignore_index=True).to_csv(target / "metrics.csv", index=False)
            torch.save({"backbone_sha256": checkpoint, "macro": head.state_dict(), "lr": adapter.state_dict()},
                       target / "adapters.pt")
            macro_arms = {key: prediction[key][high] for key in ("hard_zero", "tcis", "t11_hard_zero", "t11_tcis")}
            pooled = diagnostic(macro_arms, xy[centers[high]], labels[high])
            pd.DataFrame(pooled).assign(model=kind).to_csv(target / "t11_macro_excess.csv", index=False)
            rows = []
            for locus in np.unique(labels[high]):
                at = labels[high] == locus
                if at.sum() >= 3:
                    for arm, values in macro_arms.items():
                        result = center_null(values[at], xy[centers[high]][at], cap=min(4, (int(at.sum()) - 1) // 2))
                        rows.append({"locus": locus, "intervention": arm, **result})
            pd.DataFrame(rows).assign(model=kind).to_csv(target / "t11_rank_capped.csv", index=False)
            save_json(target / "audit.json", {"model": kind, "base_checkpoint_sha256": checkpoint, "device": args.device,
                                               "native_same_device_hard_zero_replay_passed": True,
                                               "engaging_replay": replay, "macro": macro_audit,
                                               "biophysical_lr": lr_audit, "t12_lr_jacobian": jacobians,
                                               "wall_seconds": perf_counter() - clock})
            print(f"{kind}: native replay passed; saved all ablation scores", flush=True)
    save_json(args.out / "t10_t12_audit.json", {
        "fit_mice": sorted(set(panel.mice[panel.train])), "heldout_mouse": HELDOUT, "device": args.device,
        "clean_training_nodes": len(panel.train), "clean_training_examples_for_modules": len(ids),
        "clean_validation_nodes": len(panel.val), "clean_validation_examples_for_t11_selection": len(validation),
        "evaluation_centers": len(centers), "high_tier_centers": int(high.sum()), "receiver_instances": len(group),
        "collecTRI_sha256": file_sha(REGULONS), "lr_reference_sha256": file_sha(Path("data/processed/mouse_lr_consensus.parquet")),
        "macro_graphs": field, "macro_coordinates": "Euclidean distances only; frozen encoder and decoder weights",
        "macro_latent": "weighted 16-mode Galerkin graph-Laplacian projection of 75/150 um subtype anchors plus 150 um fractions",
        "local_twins": int((twins >= 0).sum()), "test_time_mask_channels": int(np.any(lr.gate > 0, axis=0).sum()),
        "lr_matching_complexes": lr.n_supported, "lr_fitted_complexes": len(lr.pairs),
        "contrast": "counterfactual versus identically processed wild-type input on the same case ring",
        "wall_seconds": perf_counter() - start,
    })
    if all((args.out / model / "audit.json").is_file() for model in MODELS):
        identification = fit_identifiability(panel, strata, masks["ligand_mask"])
        print(scoring(args.out, pd.read_csv(ANALYSIS / "indomain_benchmark.csv"), identification,
                      args.input_dir).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--train-examples", type=int, default=4096)
    parser.add_argument("--validation-examples", type=int, default=1024)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not (128 <= args.train_examples <= 10000 and 128 <= args.validation_examples <= 2048):
        parser.error("Expected 128–10,000 training and 128–2,048 validation examples")
    seed_all()
    torch.set_num_threads(6)
    with threadpool_limits(limits=6, user_api="blas"):
        run(args)


if __name__ == "__main__":
    main()
