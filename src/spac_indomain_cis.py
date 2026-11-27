"""Fit and validate the SPAC-seq sender intervention using clean training controls."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src.t10_broad_cis import K, RIDGE, THETA
from src.trans_pools import PSEUDOCOUNT

REGULONS = Path("data/processed/mouse_tf_regulons.parquet")


def fit_cis(panel, loci):
    genes = pd.Index(panel.genes)
    sources = genes.get_indexer(loci)
    if (sources < 0).any() or not panel.clean[panel.train].all():
        raise ValueError("Cis fitting requires modeled loci and clean training controls")
    known = pd.read_parquet(REGULONS, columns=["source", "target", "weight", "directed"])
    known = known.loc[known.directed & known.source.isin(loci) & known.target.isin(genes)]
    regulon = {locus: group.groupby("target").weight.sum() for locus, group in known.groupby("source")}
    result = []
    support = []
    for subtype in panel.domain_names:
        ids = panel.train[panel.types[panel.train] == subtype]
        counts = panel.counts[ids]
        libraries = panel.full_library[ids]
        frequencies = (np.asarray(counts.sum(0, dtype=np.float64)).ravel() / libraries.sum(dtype=np.float64)).astype(np.float32)
        detected = counts.getnnz(axis=0)
        first = np.zeros(len(genes), dtype=np.float64)
        second = np.zeros_like(first)
        cross = np.zeros((len(loci), len(genes)), dtype=np.float64)
        for start in range(0, len(ids), 512):
            rows = slice(start, start + 512)
            observed = counts[rows].toarray().astype(np.float32)
            exposure = libraries[rows, None]
            mu = exposure * frequencies
            sd = np.sqrt(mu + mu**2 / THETA)
            residual = np.clip((observed - mu) / np.maximum(sd, 1e-8), -np.sqrt(len(ids)), np.sqrt(len(ids)))
            first += residual.sum(axis=0, dtype=np.float64)
            second += np.einsum("ij,ij->j", residual, residual, dtype=np.float64)
            cross += residual[:, sources].T @ residual
        mean = first / len(ids)
        variance = np.maximum(second / len(ids) - mean**2, 0.)
        cov = cross / len(ids) - np.outer(mean[sources], mean)
        reference_library = float(np.median(libraries))
        reference_mu = reference_library * frequencies
        reference_sd = np.sqrt(reference_mu + reference_mu**2 / THETA)
        eligible = (detected >= max(5, .05 * len(ids))) & (variance > 1e-7)
        for i, (locus, source) in enumerate(zip(loci, sources)):
            tail = max(0., (reference_mu[source] - 3 * np.sqrt(variance[source]) * reference_sd[source])
                       * 10000 / reference_library)
            keep = eligible.copy()
            keep[source] = False
            if detected[source] < 5 or variance[source] <= 1e-7:
                keep[:] = False
            association = cov[i] / np.sqrt(np.maximum(variance[source] * variance, 1e-20))
            kind = "CollecTRI" if locus in regulon else "top32_ridge"
            if kind == "CollecTRI":
                signed = regulon[locus].reindex(genes).fillna(0).to_numpy()
                targets = np.flatnonzero(keep & (signed * association > 0))
            else:
                targets = np.flatnonzero(keep)
                targets = targets[np.argsort(-np.abs(association[targets]), kind="stable")[:K]]
                targets = targets[np.abs(association[targets]) > 1e-8]
            slopes = cov[i, targets] * reference_sd[targets] / (
                (1 + RIDGE) * max(variance[source] * reference_sd[source], 1e-12))
            result.extend((locus, subtype, genes[j], float(slope), float(association[j]))
                          for j, slope in zip(targets, slopes))
            support.append((locus, subtype, kind, len(ids), int(detected[source]), float(tail), len(targets)))
        print(f"T10 fit: {subtype}, {len(ids):,} clean training cells", flush=True)
    edges = pd.DataFrame(result, columns=["locus", "subtype", "gene", "slope", "residual_rho"])
    strata = pd.DataFrame(support, columns=["locus", "subtype", "method", "n_train", "n_source_detected",
                                           "source_tail_cp10k", "n_downstream_genes"])
    return edges, strata


def fit_identifiability(panel, strata, ligand_mask):
    """Use the same pooled within-subtype log1p variance and ligand covariance as Hippocampus."""
    loci = np.unique(strata.locus)
    source, ligand = pd.Index(panel.genes).get_indexer(loci), np.flatnonzero(ligand_mask)
    variance = np.zeros(len(loci))
    covariance = np.zeros((len(loci), len(ligand)))
    for subtype in panel.domain_names:
        rows = panel.train[panel.types[panel.train] == subtype]
        block = panel.lognorm[rows]
        x, y = block[:, source].astype(np.float64), block[:, ligand].astype(np.float64)
        x_sum, y_sum = np.asarray(x.sum(0)).ravel(), np.asarray(y.sum(0)).ravel()
        variance += np.asarray(x.multiply(x).sum(0)).ravel() - x_sum**2 / len(rows)
        covariance += (x.T @ y).toarray() - np.outer(x_sum, y_sum) / len(rows)
    variance /= len(panel.train)
    covariance /= len(panel.train)
    keep = source[:, None] != ligand[None, :]
    rms = np.sqrt(np.sum(covariance**2 * keep, axis=1) / keep.sum(1))
    directed = np.isin(loci, strata.loc[strata.method.eq("CollecTRI"), "locus"])
    return pd.DataFrame({"locus": loci, "n_train_ctrl": len(panel.train), "n_nonself_ligands": keep.sum(1),
                         "wt_within_subtype_variance": variance, "rms_covariance_with_ligands": rms,
                         "has_directed_regulon": directed, "I_g": variance * rms,
                         "I_g_regulon_sensitivity": variance * rms * (1 + directed)})


def apply_cis(panel, centers, profiles, edges, strata):
    genes = pd.Index(panel.genes)
    wildtype = torch.expm1(profiles["wildtype"])
    state = torch.expm1(profiles["hard_zero"])
    lookup = dict(tuple(edges.groupby(["locus", "subtype"], sort=False)))
    labels, subtypes = panel.guides[centers], panel.types[centers]
    audit = []
    for row in strata.itertuples():
        rows = np.flatnonzero((labels == row.locus) & (subtypes == row.subtype))
        if not len(rows):
            continue
        column = genes.get_loc(row.locus)
        base = wildtype[rows, column]
        tail = base.clamp(max=row.source_tail_cp10k) if row.n_source_detected >= 5 else torch.zeros_like(base)
        state[rows, column] = tail
        if row.n_downstream_genes:
            group = lookup[(row.locus, row.subtype)]
            columns = genes.get_indexer(group.gene)
            slopes = torch.as_tensor(group.slope.to_numpy(copy=True), dtype=base.dtype, device=base.device)
            state[rows[:, None], columns] = (wildtype[rows[:, None], columns] + (tail - base)[:, None] * slopes).clamp_min(0)
        audit.append({"locus": row.locus, "subtype": row.subtype, "method": row.method, "n_centers": len(rows),
                      "n_downstream_genes": row.n_downstream_genes})
    stable = torch.as_tensor(labels == "non_targeting_control", device=state.device)[:, None]
    return torch.where(stable, profiles["wildtype"], state.log1p()), pd.DataFrame(audit)


def validate_cis(panel, centers, profiles, tcis, edges):
    labels = panel.guides[centers]
    base = torch.expm1(profiles["wildtype"]).cpu().numpy()
    original = torch.expm1(panel.tensor(panel.lognorm, centers)).cpu().numpy()
    predicted = torch.expm1(tcis).cpu().numpy()
    hard_zero = torch.expm1(profiles["hard_zero"]).cpu().numpy()
    rows = []
    for locus in sorted(set(labels) - {"non_targeting_control"}):
        at = labels == locus
        eligible = ((original[at] > 0).sum(0) + (base[at] > 0).sum(0)) >= .1 * at.sum()
        eligible[panel.genes == locus] = False
        support = eligible & np.isin(panel.genes, edges.loc[edges.locus == locus, "gene"])
        logs = np.log2(np.stack([x[at].mean(0) for x in (original, predicted, hard_zero, base)]) + PSEUDOCOUNT)
        measured, fit, zero = logs[:3] - logs[3]
        directional = support & (np.abs(fit) > 1e-6) & (np.abs(measured) > .5)
        rho = (spearmanr(fit[eligible], measured[eligible]).statistic
               if eligible.sum() > 2 and np.ptp(fit[eligible]) > 0 and np.ptp(measured[eligible]) > 0 else np.nan)
        rows.append({"locus": locus, "n_heldout_centers": at.sum(), "tested_non_source_genes": eligible.sum(),
                     "supported_tested_genes": support.sum(), "n_directional_genes": directional.sum(),
                     "directional_sign_agreement": (np.mean(np.sign(fit[directional]) == np.sign(measured[directional]))
                                                    if directional.any() else np.nan),
                     "cis_spearman": rho, "tcis_mae": np.abs(fit[eligible] - measured[eligible]).mean(),
                     "hard_zero_mae": np.abs(zero[eligible] - measured[eligible]).mean()})
    return pd.DataFrame(rows)
