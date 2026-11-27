"""Cell-level cis QC, independent of the spatial trans matching cohort."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse, stats

METHOD_SOURCE = "https://pmc.ncbi.nlm.nih.gov/articles/PMC8717684/"


def bh_adjust(p):
    p = np.asarray(p, dtype=float)
    assert p.ndim == 1 and np.isfinite(p).all()
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1)
    return result


def stratum_rank_moments(cases, controls):
    """Tie-corrected centered rank sums/variances, including the implicit zero tie."""
    cases, controls = cases.tocsc(), controls.tocsc()
    pooled = sparse.vstack([cases, controls], format="csc")
    pooled.eliminate_zeros()
    n1, n0 = cases.shape[0], controls.shape[0]
    n = n1 + n0
    assert n1 > 0 and n0 > 0 and n > 1 and (pooled.data >= 0).all()
    numerator, variance = np.zeros(pooled.shape[1]), np.zeros(pooled.shape[1])
    for gene in range(pooled.shape[1]):
        first, last = pooled.indptr[gene:gene + 2]
        values = pooled.data[first:last]
        positions = pooled.indices[first:last]
        nzero = n - len(values)
        zero_rank = (nzero + 1) / 2
        ranks = stats.rankdata(values, method="average") + nzero
        rank_sum = n1 * zero_rank + (ranks[positions < n1] - zero_rank).sum()
        numerator[gene] = rank_sum - n1 * (n + 1) / 2
        _, ties = np.unique(values, return_counts=True)
        ties = ties.astype(np.float64)
        tie_sum = float(nzero)**3 - nzero + np.sum(ties**3 - ties)
        variance[gene] = max(n1 * n0 / 12 * ((n + 1) - tie_sum / (n * (n - 1))), 0)
    return numerator, variance


def van_elteren(strata):
    """Asymptotic van Elteren test; weights 1/(n_stratum+1), midranks, tie correction."""
    numerator, variance = None, None
    for cases, controls in strata:
        u, v = stratum_rank_moments(cases, controls)
        weight = 1 / (cases.shape[0] + controls.shape[0] + 1)
        if numerator is None:
            numerator, variance = np.zeros_like(u), np.zeros_like(v)
        numerator += weight * u
        variance += weight**2 * v
    assert numerator is not None
    z = np.divide(numerator, np.sqrt(variance), out=np.zeros_like(numerator), where=variance > 0)
    return z, 2 * stats.norm.sf(np.abs(z))


def cis_gate(table):
    """User calibration: benchmark rank<=4, benchmark count>=100, FDR10 count>=25."""
    if "cohort" in table:
        table = table[table.cohort == "single_targeting_guide_primary"]
    assert len(table) == 17 and table.locus.is_unique
    locus = table.set_index("locus").loc["Lrrk2"]
    rank = int(table.set_index("locus").n_degs_benchmark.rank(ascending=False, method="min").loc["Lrrk2"])
    rank_ok = rank <= 4
    count_ok = bool(locus.n_degs_benchmark >= 100)
    fdr_ok = bool(locus.n_degs_fdr10 >= 25)
    return {"passed": rank_ok and count_ok and fdr_ok, "benchmark_rank": rank,
            "benchmark_rank_passed": rank_ok, "benchmark_count_passed": count_ok, "fdr10_count_passed": fdr_ok,
            "calibration": "explicit user update: benchmark rank<=4/17 AND benchmark>=100 AND FDR10>=25",
            "Lrrk2": locus.to_dict()}


NEURONAL_TYPE_MAP = {"Excitatory_CA1": "CA1_Pyr", "Excitatory_CA3": "CA3_Pyr",
                     "Dentate_Granule": "DG_Granule", "Inhibitory": "Interneuron"}


def neuronal_lrrk2_qc(expression, obs, guides, loci):
    obs = obs.copy()
    obs["n_targeting_guides"] = np.asarray((guides[:, np.asarray(loci) != "safe_harbour_ntc"] > 0).sum(axis=1)).ravel()
    neuronal = obs.cell_type.isin(set(NEURONAL_TYPE_MAP) | set(NEURONAL_TYPE_MAP.values())).to_numpy()
    mask = (np.asarray(guides[:, list(loci).index("Lrrk2")].toarray()).ravel() > 0) & (obs.n_targeting_guides.to_numpy() == 1) & neuronal
    safe = obs.guide_target.astype(str).to_numpy() == "safe_harbour_ntc"
    summary, values, strata = evaluate_locus(expression, obs, mask, safe, "Lrrk2_neuronal")
    summary["cohort"] = "single_targeting_guide_neuronal_sensitivity"
    summary["gating"] = False
    return summary, values, strata


def evaluate_locus(expression, obs, case_mask, safe_only, locus, min_detection=0.05):
    case_indices = np.flatnonzero(case_mask & obs.analysis_eligible.to_numpy())
    assert len(case_indices), f"No centers for {locus}"
    strata, audit = [], []
    for (mouse, cell_type), frame in obs.iloc[case_indices].groupby(["mouse_id", "cell_type"], observed=True):
        rows = obs.index.get_indexer(frame.index)
        membership = (obs.mouse_id == mouse).to_numpy() & (obs.cell_type == cell_type).to_numpy()
        safe = np.flatnonzero(membership & safe_only & obs.analysis_eligible.to_numpy())
        if len(safe) >= 10:
            controls, control_source = safe, "safe_harbour"
        else:
            controls = np.flatnonzero(membership & obs.is_clean_control.to_numpy() & ~case_mask)
            control_source = "clean_control_fallback"
        assert len(controls), f"No cis control for {locus}, {mouse}, {cell_type}"
        assert not np.intersect1d(rows, controls).size
        assert not obs.is_targeting_guide.to_numpy()[controls].any()
        strata.append((expression[rows].tocsr(), expression[controls].tocsr()))
        audit.append({"locus": locus, "mouse_id": str(mouse), "cell_type": str(cell_type),
                      "n_cases": len(rows), "n_controls": len(controls), "n_safe_available": len(safe), "control_source": control_source})
    n_cases = sum(a.shape[0] for a, b in strata)
    n_controls = sum(b.shape[0] for a, b in strata)
    assert n_cases == len(case_indices), "Every requested case must be represented in a blocked comparison"
    detection = np.zeros(expression.shape[1], dtype=np.int64)
    case_mean, control_mean = np.zeros(expression.shape[1]), np.zeros(expression.shape[1])
    delta_log = np.zeros(expression.shape[1])
    for cases, controls in strata:
        detection += cases.getnnz(axis=0) + controls.getnnz(axis=0)
        weight = cases.shape[0] / n_cases
        delta_log += weight * (np.asarray(cases.mean(axis=0)).ravel() - np.asarray(controls.mean(axis=0)).ravel())
        a, b = cases.astype(np.float64), controls.astype(np.float64)
        a.data, b.data = np.expm1(a.data), np.expm1(b.data)
        case_mean += weight * np.asarray(a.mean(axis=0)).ravel()
        control_mean += weight * np.asarray(b.mean(axis=0)).ravel()
    fraction = detection / (n_cases + n_controls)
    tested = fraction >= min_detection
    assert tested.any(), f"No genes meet expression filter for {locus}"
    _, pvalues = van_elteren([(a[:, tested], b[:, tested]) for a, b in strata])
    adjusted = bh_adjust(pvalues)
    log2fc = np.log2((case_mean + 1e-6) / (control_mean + 1e-6))
    full_p, full_q = np.full(expression.shape[1], np.nan), np.full(expression.shape[1], np.nan)
    full_p[tested], full_q[tested] = pvalues, adjusted
    summary = {"locus": locus, "n_centers_all": n_cases, "n_controls": n_controls,
               "n_single_guide_centers": int((case_mask & (obs.guide_multiplicity.to_numpy() == 1)).sum()),
               "n_co_guide_centers": int((case_mask & (obs.guide_multiplicity.to_numpy() > 1)).sum()),
               "n_multitarget_centers": int((case_mask & (obs.n_targeting_guides.to_numpy() > 1)).sum()) if "n_targeting_guides" in obs else 0,
               "n_mouse_blocks": int(obs.mouse_id.iloc[case_indices].nunique()), "n_strata": len(strata),
               "n_genes_tested": int(tested.sum()), "n_degs_fdr05": int((adjusted < 0.05).sum()),
               "n_degs_fdr10": int((adjusted < 0.10).sum()),
               "n_degs_benchmark": int(((pvalues < 0.05) & (np.abs(log2fc[tested]) > 0.5)).sum()),
               "min_fdr": float(adjusted.min())}
    values = {"locus": locus, "tested": tested, "detection_fraction_union": fraction,
              "delta_mean_lognorm": delta_log, "mean_locus_linear_norm": case_mean,
              "mean_control_linear_norm": control_mean, "log2fc": log2fc,
              "pvalue_stratified": full_p, "fdr_bh": full_q}
    return summary, values, audit


def run_cis_qc(expression, obs, guides, loci, genes):
    """Primary single-target cells; the all-guide population is sensitivity only."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    expression.eliminate_zeros()
    obs = obs.copy()
    obs["n_targeting_guides"] = np.asarray((guides[:, np.asarray(loci) != "safe_harbour_ntc"] > 0).sum(axis=1)).ravel()
    eligible = obs.analysis_eligible.to_numpy()
    safe_only = (obs.guide_target.astype(str).to_numpy() == "safe_harbour_ntc")
    ordered = ["Lrrk2"] + [str(g) for g in loci if g not in ["Lrrk2", "safe_harbour_ntc"]]
    rows, strata_audit, writer = [], [], None
    destination = Path("data/processed/ground_truth_cis.parquet")
    for locus in ordered:
        column = list(loci).index(locus)
        case_mask = (np.asarray(guides[:, column].toarray()).ravel() > 0) & (obs.n_targeting_guides.to_numpy() == 1)
        summary, values, strata = evaluate_locus(expression, obs, case_mask, safe_only, locus)
        summary["cohort"] = "single_targeting_guide_primary"
        assert summary["n_multitarget_centers"] == 0
        values["gene"] = np.asarray(genes).astype(str)
        table = pa.Table.from_pandas(pd.DataFrame(values), preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(destination.with_name(destination.name + ".partial"), table.schema)
        writer.write_table(table)
        rows.append(summary)
        strata_audit.extend(strata)
        print("Cis QC:", json.dumps(summary), flush=True)
    writer.close()
    destination.with_name(destination.name + ".partial").replace(destination)
    table = pd.DataFrame(rows).sort_values("locus")
    for metric in ["fdr10", "benchmark"]:
        table["rank_" + metric] = table["n_degs_" + metric].rank(ascending=False, method="min").astype(int)
    neuron_summary, neuron_values, neuron_strata = neuronal_lrrk2_qc(expression, obs, guides, loci)
    table = pd.concat([table, pd.DataFrame([neuron_summary])], ignore_index=True)
    table.to_csv("outputs/t02_cis_qc.csv", index=False)
    pd.DataFrame(strata_audit).to_csv("outputs/t02_cis_control_strata.csv", index=False)
    sensitivity_path = Path("outputs/t02_cis_qc_all_guides.csv")
    if sensitivity_path.exists():
        sensitivity_table = pd.read_csv(sensitivity_path)
        for locus in ordered:
            j = list(loci).index(locus)
            actual_count = int(((np.asarray(guides[:, j].toarray()).ravel() > 0) & eligible).sum())
            saved_count = int(sensitivity_table.set_index("locus").loc[locus, "n_centers_all"])
            assert actual_count == saved_count, "All-guide sensitivity cache cohort changed"
        sensitivity = sensitivity_table.set_index("locus").loc["Lrrk2"].to_dict()
        sensitivity_source = str(sensitivity_path)
    else:
        all_guides = np.asarray(guides[:, list(loci).index("Lrrk2")].toarray()).ravel() > 0
        sensitivity, _, _ = evaluate_locus(expression, obs, all_guides, safe_only, "Lrrk2_all_guide_sensitivity")
        sensitivity_source = "recomputed_Lrrk2_all_guides"
    report = {"estimator": "van Elteren, weights 1/(N_stratum+1), zero/midrank tie correction, two-sided asymptotic normal p values",
              "method_source": METHOD_SOURCE, "blocks": ["mouse_id", "cell_type"],
              "case_rule": "positive count in the tested locus channel AND n_targeting_guides==1; no spatial-annulus exclusion",
              "control_rule": "same mouse/subtype safe-harbour-only cells if >=10 available; otherwise all same-stratum is_clean_control cells",
              "gene_filter": "detected in >=5% of evaluated case/control union; BH applied only to tested genes",
              "log2fc": "case-stratum-count-weighted linear library-normalized means; log2((case+1e-6)/(control+1e-6))",
              "benchmark_count_definition": "stratified p<0.05 and abs(log2FC)>0.5, as requested; distinct from BH FDR counts",
              "co_guide_limit": "n_targeting_guides>=1 all-guide cells are a secondary sensitivity; primary cis and trans exclude co-delivered second knockouts",
              "all_guide_Lrrk2_sensitivity": sensitivity, "all_guide_sensitivity_source": sensitivity_source,
              "primary_cohort": "single_targeting_guide", "neuronal_sensitivity": neuron_summary,
              "neuronal_type_map": NEURONAL_TYPE_MAP, "gate": cis_gate(table)}
    Path("outputs/t02_cis_estimator_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
