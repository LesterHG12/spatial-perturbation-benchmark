"""Shared receiver-pool and single-target definitions for T02/T03."""
import numpy as np
import pandas as pd
from scipy import sparse


NEURONAL_TYPES = {"Excitatory_CA1", "Excitatory_CA3", "Dentate_Granule", "Inhibitory",
                  "CA1_Pyr", "CA3_Pyr", "DG_Granule", "Interneuron"}
GLIAL_TYPES = {"Astrocyte", "Microglia", "Oligodendrocyte", "OPC"}
RECEIVER_POOLS = ("All", "Neuronal", "Glial")
PSEUDOCOUNT = 1e-6


def single_target_labels(guides, loci):
    loci = np.asarray(loci, str)
    target_columns = np.flatnonzero(loci != "safe_harbour_ntc")
    active = (guides[:, target_columns] > 0).tocsr()
    n_targeting = np.asarray(active.sum(axis=1)).ravel()
    labels = np.full(len(n_targeting), "Unassigned", dtype=object)
    one = np.flatnonzero(n_targeting == 1)
    labels[one] = loci[target_columns][active[one].indices]
    labels[n_targeting > 1] = "MultiTarget"
    safe = np.asarray(guides[:, list(loci).index("safe_harbour_ntc")].toarray()).ravel() > 0
    labels[safe & (n_targeting == 0)] = "safe_harbour_ntc"
    return labels.astype(str), n_targeting


def receiver_pool_mask(obs, pool):
    eligible = (obs.guide_umi_count.to_numpy() == 0) & ~obs.is_perturbed.to_numpy() & obs.analysis_eligible.to_numpy()
    if pool == "All":
        return eligible
    types = NEURONAL_TYPES if pool == "Neuronal" else GLIAL_TYPES if pool == "Glial" else None
    if types is None:
        raise ValueError(pool)
    return eligible & obs.cell_type.isin(types).to_numpy()


def pool_profiles(graph, obs, expression, linear_expression, centers, controls, pool):
    """Keep all ten original controls; never zero-impute an empty lineage ring."""
    clean = (graph @ sparse.diags(receiver_pool_mask(obs, pool).astype(np.float32))).tocsr()
    counts = np.asarray(clean.sum(axis=1)).ravel()
    valid = (counts[centers] >= 5) & (counts[controls] >= 1).all(axis=1)
    selected, selected_controls = centers[valid], controls[valid]
    ring = sparse.diags(1.0 / np.maximum(counts, 1)) @ clean
    matches = sparse.csr_matrix((np.full(len(selected)*10, 0.1, np.float32),
               (np.repeat(np.arange(len(selected)), 10), selected_controls.ravel())), shape=(len(selected), len(obs)))
    case = (ring[selected] @ linear_expression).tocsr()
    control = ((matches @ ring) @ linear_expression).tocsr()
    delta_log = ((ring[selected] - matches @ ring) @ expression).tocsr()
    precision = 1.0 / (1.0 / counts[selected] + (1.0 / counts[selected_controls]).sum(axis=1)/100.0)
    return {"centers": selected, "controls": selected_controls, "valid": valid,
            "case_linear": case, "control_linear": control, "delta_mean_lognorm": delta_log,
            "precision": precision, "receiver_counts": counts[selected], "control_receiver_counts": counts[selected_controls]}


def pooled_effect(case, control, weights):
    weights = np.asarray(weights, float)
    if len(weights) == 0:
        return np.full(case.shape[1], np.nan)
    a = np.asarray(case.T @ weights).ravel() / weights.sum()
    b = np.asarray(control.T @ weights).ravel() / weights.sum()
    return np.log2((a + PSEUDOCOUNT)/(b + PSEUDOCOUNT))


def systema(raw, targets, ntc):
    """Missing loci remain missing; callers must audit the centering family."""
    ntc_subtracted = raw - raw[ntc]
    finite_targets = targets[np.isfinite(raw[targets]).all(axis=1)]
    if not len(finite_targets) or not np.isfinite(raw[ntc]).all():
        return np.full_like(raw, np.nan)
    return ntc_subtracted - ntc_subtracted[finite_targets].mean(axis=0)
