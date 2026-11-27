"""Train-only subtype ridge propagation, with the original directed TF operator."""
import argparse
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch

from src.center_spectral_null import MOUSE, OUTPUT
from src.phase2_runtime import save_json
from src.t10_cis_pilot import COVERED_LOCI, METHOD as PILOT, pilot_sender_states, validate_pilot_fit
from src.trans_pools import PSEUDOCOUNT

METHOD = "tcis_broad"
K = 32
THETA = 100.
RIDGE = .5
PILOT_DIR = Path("outputs/phase4_colab")


def fit(data, loci, genes):
    """Stream residual cross-products between the requested sources and native features."""
    source = genes.get_indexer(loci)
    assert (source >= 0).all() and len(data.train) == 96300
    assert (data.obs.min_dist_to_targeting_cell_um.iloc[data.train] > 80.).all()
    types = data.obs.cell_type.astype(str).to_numpy()
    counts = ad.io.sparse_dataset(data.source["counts"])
    library = data.library.numpy()
    rows = []
    for subtype in np.unique(types[data.train]):
        ids = data.train[types[data.train] == subtype]
        exposure = library[ids]
        chunks = np.array_split(ids, (len(ids) + 1023) // 1024)
        sums = np.zeros(len(genes), dtype=np.float64)
        detected = np.zeros(len(genes), dtype=np.int64)
        for batch in chunks:
            x = counts[batch][:, data.features]
            sums += np.asarray(x.sum(0, dtype=np.float64)).ravel()
            detected += x.getnnz(axis=0)
        fractions = (sums / exposure.sum(dtype=np.float64)).astype(np.float32)
        r_sum, r_sq = np.zeros((2, len(genes)), dtype=np.float64)
        cross = np.zeros((len(source), len(genes)), dtype=np.float64)
        for batch in chunks:
            mu = library[batch, None] * fractions[None, :]
            sd = np.sqrt(mu + mu**2 / THETA)
            residual = (counts[batch][:, data.features].toarray() - mu) / np.maximum(sd, 1e-8)
            residual = np.clip(residual, -np.sqrt(len(ids)), np.sqrt(len(ids)))
            r_sum += residual.sum(0, dtype=np.float64)
            r_sq += np.einsum("ij,ij->j", residual, residual, dtype=np.float64)
            cross += residual[:, source].T @ residual
        mean = r_sum / len(ids)
        variance = np.maximum(r_sq / len(ids) - mean**2, 0.)
        cov = cross / len(ids) - np.outer(mean[source], mean)
        lib_ref = float(np.median(exposure))
        scale = np.sqrt(lib_ref * fractions + (lib_ref * fractions)**2 / THETA)
        for locus, s, association in zip(loci, source, cov):
            tail = max(0., float((lib_ref * fractions[s] - 3 * np.sqrt(variance[s]) * scale[s]) * 10000 / lib_ref))
            r = association / np.sqrt(np.maximum(variance[s] * variance, 1e-20))
            ok = (detected >= max(5, .05 * len(ids))) & (variance > 1e-7)
            ok[s] = False
            if detected[s] < 5 or variance[s] <= 1e-7:
                ok[:] = False
            targets = np.flatnonzero(ok)
            targets = targets[np.argsort(-np.abs(r[targets]), kind="stable")[:K]]
            slopes = association[targets] * scale[targets] / ((1 + RIDGE) * max(variance[s] * scale[s], 1e-12))
            rows.append({"locus": locus, "subtype": subtype, "gene": locus, "slope": 0.,
                         "source_tail": tail, "n_train_subtype": len(ids), "residual_r": 1.})
            rows.extend({"locus": locus, "subtype": subtype, "gene": genes[j], "slope": slope,
                         "source_tail": tail, "n_train_subtype": len(ids), "residual_r": r[j]}
                        for j, slope in zip(targets, slopes))
        print(f"Ridge sufficient statistics: {subtype} ({len(ids):,} clean training cells)", flush=True)
    return pd.DataFrame(rows)


def broad_sender_states(data, centers, labels, wt, hard_zero, fit_dir, weights):
    pilot, audit = pilot_sender_states(data, labels, wt, fit_dir)
    result = hard_zero.clone()
    genes = pd.Index(data.genes[data.full_indices])
    types = data.obs.cell_type.astype(str).to_numpy()[centers]
    tf = np.isin(labels, list(COVERED_LOCI))
    result[tf] = pilot[PILOT][tf]
    for (locus, subtype), group in weights.groupby(["locus", "subtype"]):
        rows = np.flatnonzero((labels == locus) & (types == subtype))
        if not len(rows):
            continue
        source = genes.get_loc(locus)
        targets = group[group.gene != locus]
        columns = genes.get_indexer(targets.gene)
        base = wt[rows, source]
        dose = torch.minimum(base, torch.as_tensor(group.source_tail.iloc[0], dtype=wt.dtype)) - base
        result[rows, source] = base + dose
        if len(columns):
            slopes = torch.as_tensor(targets.slope.to_numpy(copy=True), dtype=wt.dtype)
            result[rows[:, None], columns] = (wt[rows[:, None], columns] + dose[:, None] * slopes).clamp_min(0.)
    assert torch.isfinite(result).all() and (result >= 0).all()
    return result, {**audit, "fitted_loci": sorted(set(weights.locus) | COVERED_LOCI),
                    "hard_zero_only_loci": sorted(set(labels) - set(weights.locus) - COVERED_LOCI - {"safe_harbour_ntc"}),
                    "expanded_operator": "subtype-specific ridge on train_ctrl Pearson residuals",
                    "broad_changed_sender_fraction": float(torch.any(result != hard_zero, dim=1).float().mean())}


def validate(data, weights, genes):
    """Predict T02 cis-LFC on the exact matched control strata, with archived case weights."""
    strata = pd.read_csv("outputs/t02_cis_control_strata.csv")
    truth = pd.read_parquet("data/processed/ground_truth_cis.parquet",
                            columns=["locus", "gene", "tested", "log2fc", "mean_control_linear_norm", "fdr_bh"])
    tf, _ = validate_pilot_fit(PILOT_DIR)
    lookup = dict(tuple(weights.groupby(["locus", "subtype"])))
    mouse = data.obs.mouse_id.astype(str).to_numpy()
    cell = data.obs.cell_type.astype(str).to_numpy()
    safe = ((data.obs.guide_target.astype(str) == "safe_harbour_ntc") & data.obs.analysis_eligible).to_numpy()
    clean = data.obs.is_clean_control.to_numpy()
    details, summary = [], []
    for locus in sorted(set(weights.locus) | COVERED_LOCI):
        measured = truth.loc[truth.locus == locus].set_index("gene").loc[genes]
        means = measured.mean_control_linear_norm.to_numpy()
        delta = np.zeros(len(genes), dtype=np.float64)
        edited_source_mean = 0.
        s = genes.get_loc(locus)
        group = strata[strata.locus == locus]
        rebuilt = np.zeros(len(genes), dtype=np.float64)
        n_cases = group.n_cases.sum()
        for block in group.itertuples():
            in_stratum = (mouse == block.mouse_id) & (cell == block.cell_type)
            ids = np.flatnonzero(in_stratum & (safe if block.control_source == "safe_harbour" else clean))
            assert len(ids) == block.n_controls, (locus, block, len(ids))
            x = data.x.matrix[ids]
            x.data = np.expm1(x.data)
            magnitude = block.n_cases / n_cases
            rebuilt += magnitude * np.asarray(x.mean(0)).ravel()
            base = x[:, s].toarray().ravel()
            if locus in COVERED_LOCI:
                targets = tf[tf.source == locus]
                columns = genes.get_indexer(targets.target)
                original = x[:, columns].toarray()
                edited = np.expm1(np.maximum(np.log1p(original) + targets.predicted_log1p_shift_from_mean.to_numpy(), 0))
                edited_source = np.zeros_like(base)
            else:
                fitted = lookup[(locus, block.cell_type)]
                targets = fitted[fitted.gene != locus]
                columns = genes.get_indexer(targets.gene)
                original = x[:, columns].toarray()
                edited_source = np.minimum(base, fitted.source_tail.iloc[0])
                dose = edited_source - base
                edited = np.maximum(original + dose[:, None] * targets.slope.to_numpy(), 0.)
            delta[columns] += magnitude * (edited - original).mean(0)
            edited_source_mean += magnitude * edited_source.mean(dtype=np.float64)
        np.testing.assert_allclose(rebuilt, means, rtol=2e-4, atol=1e-5)
        pred = np.log2((np.maximum(means + delta, 0) + PSEUDOCOUNT) / (means + PSEUDOCOUNT))
        pred[s] = np.log2((edited_source_mean + PSEUDOCOUNT) / (means[s] + PSEUDOCOUNT))
        hard = np.zeros(len(genes))
        hard[s] = np.log2(PSEUDOCOUNT / (means[s] + PSEUDOCOUNT))
        valid = measured.tested.to_numpy()
        downstream = valid & (np.arange(len(genes)) != s)
        touched = downstream & (np.abs(delta) > 1e-9)
        y = measured.log2fc.to_numpy()
        rho = float(spearmanr(pred[downstream], y[downstream]).statistic) if np.ptp(pred[downstream]) else 0.
        summary.append({"locus": locus, "n_t02_centers": int(n_cases), "n_tested_modeled": int(valid.sum()),
                        "n_shifted_tested_downstream": int(touched.sum()), "rho_downstream": rho,
                        "rmse_downstream": np.sqrt(np.mean((pred[downstream] - y[downstream])**2)),
                        "hard_zero_rmse_downstream": np.sqrt(np.mean(y[downstream]**2)),
                        "sign_agreement_shifted": np.mean(np.sign(pred[touched]) == np.sign(y[touched])) if touched.any() else np.nan,
                        "measured_source_lfc": y[s], "predicted_source_lfc": pred[s], "hard_zero_source_lfc": hard[s]})
        details.append(pd.DataFrame({"locus": locus, "gene": genes, "t02_tested": valid, "measured_lfc": y,
                                    "predicted_lfc": pred, "hard_zero_lfc": hard, "t02_fdr": measured.fdr_bh.to_numpy()}))
    pd.concat(details, ignore_index=True).to_csv(OUTPUT / "t10_cis_validation_genes.csv", index=False)
    table = pd.DataFrame(summary)
    table.to_csv(OUTPUT / "t10_cis_validation.csv", index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    from src.t11_cpu_data import CpuT11Data

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    manifest = json.loads(Path("outputs/primary_evaluation_loci.json").read_text())
    loci = sorted((set(manifest["high_loci"]) | {"Lrrk2"}) - COVERED_LOCI)
    data = CpuT11Data(MOUSE)
    genes = pd.Index(data.genes[data.full_indices])
    if args.validate_only:
        validate(data, pd.read_csv(OUTPUT / "t10_broad_ridge.csv"), genes)
        raise SystemExit(0)
    weights = fit(data, loci, genes)
    weights.to_csv(OUTPUT / "t10_broad_ridge.csv", index=False)
    save_json(OUTPUT / "t10_broad_fit_audit.json", {
        "n_train_ctrl": len(data.train), "train_mice": sorted(set(data.obs.mouse_id.iloc[data.train])),
        "ridge_loci": loci, "retained_collectri_tf": sorted(COVERED_LOCI), "top_k": K, "theta": THETA,
        "standardized_ridge": RIDGE, "target_selection": "top absolute residual correlation within sender subtype",
        "interaction_prior": "No complete mouse OmniPath or STRING interaction graph located locally; LIANA intercell is not a substitute.",
        "source_dose": "reduce to the lesser of input abundance and train subtype mean minus three Pearson-residual SD in normalized units, floored at zero",
        "fit_seconds": time.perf_counter() - start,
    })
    validate(data, weights, genes)
