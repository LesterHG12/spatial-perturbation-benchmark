"""Build the paper tables and vector figures from completed SPAC-seq artifacts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("outputs")
SPAC = OUT / "spac_replication"
RUN = SPAC / "gpu_indomain"
FOLLOWUP = SPAC / "cpu_followup"
FIGURES = OUT / "paper_figures" / "spac_replication"
INDOMAIN = RUN / "mit_engaging" / "analysis"
ABLATION = RUN / "mit_engaging" / "ablation"
FINAL_AUDIT = RUN / "mit_engaging" / "final_cpu_audit"
MODEL = {"cellina_mlp": "Cellina MLP", "cellina_gat": "Cellina GAT", "refspatialvae": "RefSpatialVAE"}
INTERVENTION = {"hard_zero": "Hard zero", "lr_mask_hard_zero": "LIANA mask + hard zero",
                "oracle_full": "Oracle Full", "oracle_secretome": "Oracle Secretome",
                "tcis": "+ T_cis", "t11_tcis": "+ Macro head", "t12a_tcis": "+ LR mask",
                "t12b_tcis": "+ Biophysical LR adapter",
                "lr_mask_oracle": "LIANA mask + Oracle",
                "t04_baseline": "T04 expression-only null",
                "supervised_seen_perturbation_unseen_mouse": "Seen guide / unseen mouse"}
METRICS = ["de_weighted_primary", "all_gene_systema_rho", "out_of_mouse_de_rho"]
SCORE_COLUMNS = ["Model", "Arm", "DE-weighted ρ", "All-gene ρ", "Out-of-mouse DE ρ", "% ceiling"]
RING = {"knn_15": "15-NN", "juxtacrine_ring_um": "0-25 µm", "paracrine_ring_um": "25-80 µm"}
BLUE, TEAL, GOLD, GRAY = "#365C8D", "#047F77", "#B97016", "#758090"


def table(columns, entries):
    def format_cell(value):
        if pd.isna(value):
            return "—"
        return f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value)

    return "\n".join(["| " + " | ".join(columns) + " |",
                      "| " + " | ".join("---" for _ in columns) + " |",
                      *("| " + " | ".join(map(format_cell, row)) + " |" for row in entries)])


def load():
    cpu = pd.read_csv(SPAC / "transport_summary.csv").query("analysis_subset == 'high_and_addressable'")
    assert cpu.n_loci.eq(41).all()
    spectral = pd.read_csv(FOLLOWUP / "spectral_summary.csv")
    return {
        "hippo_ceiling": pd.read_csv(OUT / "phase1_split_half_ceiling.csv"),
        "spac_ceiling": pd.read_csv(FOLLOWUP / "multiring_reliability.csv"),
        "cohort": json.loads((RUN / "local_preflight.json").read_text(encoding="utf-8")),
        "hippo_count": json.loads((OUT / "t02_ground_truth_audit.json").read_text(encoding="utf-8"))["n_matched_centers"],
        "hippo": pd.read_csv(OUT / "phase4_ablation_summary.csv"),
        "hippo_t04": pd.read_csv(OUT / "phase2_zero_shot_metrics.csv"),
        "transfer": cpu,
        "lr": pd.read_csv(RUN / "lr_enrichment_reference.csv"),
        "spectral": spectral.query("intervention == 'hard_zero'"),
        "spectral_observed": spectral.query("intervention == 'observed'").iloc[0],
        "hippo_null": json.loads((OUT / "phase4_cpu_audits/t11_null_corrected_gate.json").read_text(encoding="utf-8")),
        "cis": pd.read_csv(FOLLOWUP / "cis_summary.csv"),
        "strata": pd.read_csv(RUN / "target_strata.csv"),
        "id": pd.read_csv(OUT / "phase4_identifiability_correlations.csv").query("predictor == 'I_g'"),
        "indomain": {name: pd.read_csv(INDOMAIN / f"{name}.csv")
                     for name in ("indomain_summary", "t08_macro_pooled", "t09_indomain_jacobian")
                     if (INDOMAIN / f"{name}.csv").is_file()},
        "ablation": {name: pd.read_csv(ABLATION / f"{name}.csv") for name in (
            "spac_indomain_ablation_summary", "spac_identifiability_correlations", "t10_cis_validation",
            "t11_macro_summary") if (ABLATION / f"{name}.csv").is_file()},
        "final_audit": {name: pd.read_csv(FINAL_AUDIT / f"{name}.csv") for name in (
            "panel_decomposition", "concert_sign", "t10_matched_shuffle", "t10_matched_shuffle_by_detection",
            "hippocampus_linear_cis_shift_mouse2",
            "hippocampus_refspatialvae_lr_enrichment") if (FINAL_AUDIT / f"{name}.csv").is_file()},
    }


def engaging_tables(data):
    result = data["indomain"]
    if "indomain_summary" not in result:
        return []
    summary = result["indomain_summary"]
    ablation = data["ablation"].get("spac_indomain_ablation_summary")
    if ablation is not None:
        summary = ablation.sort_values(["heldout_mouse", "model", "stage"])
    lines = [
        "### SPAC-seq in-domain benchmark, 34 high-tier loci",
        "All three observational checkpoints use M003 as the held-out mouse. CONCERT uses three mouse-held-out "
        "folds covering all 602 matched centers. Its M003 fold shares the 226 matched centers used by the "
        "observational models, of which 162 contribute to the 34 scored loci. All comparisons use the 2,787-gene panel.",
        table(["Held-out mouse", *SCORE_COLUMNS], (
            (r.heldout_mouse, MODEL.get(r.model, "CONCERT" if r.model == "concert" else r.model),
             INTERVENTION[r.intervention],
             *(getattr(r, metric) for metric in METRICS), 100 * r.ceiling_normalized_score)
            for r in summary.itertuples())),
        "The all-gene column includes genes detected in the two other mice. The out-of-mouse DE column uses "
        "the top 200 genes per locus from those mice. The continuity DE-weighted column uses all three mice "
        "for discovery. The reported correlations average loci equally. Oracle arms use measured sender RNA. "
        "The CONCERT adapter uses the native SPAC-seq model with its paracrine head, relative ring coordinates, "
        "and matched control context for basal inference.",
        "Sources [In-domain scores](spac_replication/gpu_indomain/mit_engaging/analysis/indomain_benchmark.csv), "
        "[score parity](spac_replication/gpu_indomain/mit_engaging/analysis/score_parity_audit.json), "
        "[checkpoint audit](spac_replication/gpu_indomain/mit_engaging/results_import_audit.json), "
        "and [benchmark figure](paper_figures/spac_replication/spac_indomain_engaging.pdf).",
    ]
    if ablation is not None:
        lines.extend([
            "Every observational arm, including vanilla and Oracle, was scored from CPU inference. The CONCERT "
            "reference uses the Engaging predictions. The SPAC-seq T11 variant trains a graph-conditioned head "
            "on cached clean-control features and "
            "keeps the Engaging backbones frozen. T12a and T12b both branch from T11. T12a applies the "
            "subtype-smoothed LR mask at inference. T12b learns distance-decay weights from clean-control "
            "spatial posterior means. The Oracle arms use the vanilla backbones with measured sender RNA.",
            "Same-cohort T04 null predictions are zero shifts because the mean and composition inputs stay "
            "fixed during expression-only intervention, and Systema removes the pan-guide centroid.",
            "Sources [Full SPAC-seq ladder](spac_replication/gpu_indomain/mit_engaging/ablation/spac_indomain_ablation_ladder.csv), "
            "[method audit](spac_replication/gpu_indomain/mit_engaging/ablation/t10_t12_audit.json), "
            "and [ablation figure](paper_figures/spac_replication/spac_indomain_ablation.pdf).",
        ])
    audit = data["final_audit"]
    if "panel_decomposition" in audit:
        panel = audit["panel_decomposition"].groupby("arm").mean(numeric_only=True)
        oracle = panel.loc["oracle_full"]
        lines.extend([
            "The three-mouse and independent panels share "
            f"{oracle.panel_overlap:.0f} of 200 genes per locus on average. For Oracle Full, mean frozen-panel "
            f"ρ is {oracle.frozen_weighted_uncentered:.3f} before Systema, {oracle.frozen_weighted:.3f} after "
            f"Systema, and {oracle.frozen_unweighted:.3f} after also making the weights uniform. Using the "
            f"independent gene set gives {oracle.oom_unweighted:.3f} after Systema. The frozen transfer weighted "
            "and unweighted DE scores both use the same two-mouse discovery genes. The in-domain figure shows "
            "the two metrics whose gene sets exclude M003.",
            "Source [Scoring-panel decomposition](spac_replication/gpu_indomain/mit_engaging/final_cpu_audit/panel_decomposition.csv).",
        ])
    if "concert_sign" in audit:
        sign = audit["concert_sign"].iloc[0]
        lines.extend([
            "CONCERT computes perturbed minus control. Its mean out-of-mouse DE ρ is "
            f"{sign.mean_oom_raw:.3f} before Systema and {sign.mean_oom_systema:.3f} after. The counter-sign "
            f"sensitivity gives {sign.mean_oom_negated_deltas:.3f} and changes the number of clipped means "
            f"on the DE panel from {int(sign.n_oom_genes_clipped_native):,} to {int(sign.n_oom_genes_clipped_negated):,} "
            "out of 6,800. The table reports the original directed contrast.",
            "Source [CONCERT sign and clipping audit](spac_replication/gpu_indomain/mit_engaging/final_cpu_audit/concert_sign.csv).",
        ])
        replay_path = FINAL_AUDIT / "concert_checkpoint_replay.json"
        if replay_path.is_file():
            replay = json.loads(replay_path.read_text(encoding="utf-8"))
            lines.append(
                f"CPU checkpoint replay matched the sign of {replay['sign_agreement_abs_delta_above_0p001']:.1%} "
                f"of {replay['n_sign_entries']:,} comparable center–gene deltas above 0.001 CP10k in both runs. "
                "[Checkpoint replay](spac_replication/gpu_indomain/mit_engaging/final_cpu_audit/concert_checkpoint_replay.json)."
            )
    return lines


def engaging_diagnostics(data):
    result = data["indomain"]
    if "t08_macro_pooled" not in result or "t09_indomain_jacobian" not in result:
        return []
    spectral = result["t08_macro_pooled"]
    primary = spectral[spectral.intervention.isin(["observed", "hard_zero"])]
    lr = result["t09_indomain_jacobian"]
    lines = [
        "### E. SPAC-seq in-domain mechanistic diagnostics, M003",
        table(["Profile", "Macro energy", "Permutation null", "Excess", "Upper-tail p"],
              ((MODEL.get(r.model, "Measured receiver shift"), r.macro_centered_fraction,
                r.macro_null_mean, r.macro_excess, r.macro_p_upper) for r in primary.itertuples())),
        "Macro energy is pooled over 162 high-tier M003 centers and corrected using 200 coordinate permutations "
        "within loci. The full RFF basis saturated all individual 34-locus tests. The rank-capped sensitivity "
        "therefore reports the subset with enough centers and nonzero shifts.",
        table(["Model", "LR mass", "LR base rate", "Enrichment", "Permutation p"],
              ((MODEL[r.model], r.lr_mass_fraction, r.lr_base_rate, f"{r.lr_enrichment:.4f}×",
                f"{r.permutation_p_upper:.6f}") for r in lr.itertuples())),
        "Each in-domain Jacobian estimate uses 96 clean, guide-negative receiver-sender edges on M003 and the same "
        "1,117 / 2,787 input-feature base rate. The permutation test compares gene sets of that same size.",
        "Sources [Oracle-Cis strata](spac_replication/gpu_indomain/mit_engaging/analysis/t07_oracle_strata.csv), "
        "[pooled spectral results](spac_replication/gpu_indomain/mit_engaging/analysis/t08_macro_pooled.csv), "
        "[per-locus spectral results](spac_replication/gpu_indomain/mit_engaging/analysis/t08_macro_per_locus.csv), "
        "and [Jacobian enrichment](spac_replication/gpu_indomain/mit_engaging/analysis/t09_indomain_jacobian.csv).",
    ]
    if "spac_indomain_ablation_summary" in data["ablation"]:
        cis = data["ablation"]["t10_cis_validation"]
        correlations = data["ablation"]["spac_identifiability_correlations"]
        correlations = correlations.query("predictor == 'I_g' and metric in ['all_gene_systema_rho', 'out_of_mouse_de_rho']")
        macro = data["ablation"]["t11_macro_summary"]
        lines.extend([
            "### F. SPAC-seq cis validation, macro adaptation and identifiability",
            f"The matched M003 cis audit includes {len(cis)} targeting loci, with an estimable downstream cis "
            f"rank correlation for {cis.cis_spearman.notna().sum()}. The results compare predicted and measured "
            "non-source gene changes against the same ten control sender profiles per center.",
            table(["Model", "T10 macro excess", "T11 + T10 macro excess", "Difference (pp)"],
                  ((MODEL[r.model], r.tcis, r.t11_tcis, 100 * (r.t11_tcis - r.tcis)) for r in macro.itertuples())),
            "Macro excess subtracts a 200-permutation within-locus coordinate null. Each row uses the same "
            "162 high-tier centers on M003. The run also reports the paired hard-zero comparison and "
            "rank-capped per-locus sensitivity. Exact cross-cell Jacobian checks use 12 clean M003 edges per "
            "model and variant. This checks routing through the configured LR channels.",
            table(["SPAC-seq endpoint", "Metric", "Loci", "Spearman ρ", "Nominal p"],
                  ((r.endpoint, r.metric, r.n_loci, r.spearman, r.nominal_p) for r in correlations.itertuples())),
            "Sources [Cis validation](spac_replication/gpu_indomain/mit_engaging/ablation/t10_cis_validation.csv), "
            "[macro excess](spac_replication/gpu_indomain/mit_engaging/ablation/t11_macro_summary.csv), "
            "[LR routing](spac_replication/gpu_indomain/mit_engaging/ablation/t12_lr_routing_summary.csv), "
            "and [identifiability scores](spac_replication/gpu_indomain/mit_engaging/ablation/spac_identifiability.csv).",
        ])
    if "t10_matched_shuffle" in data["final_audit"]:
        metric = "out_of_mouse_de_rho"
        null = data["final_audit"]["t10_matched_shuffle"].groupby("model")[metric].mean()
        ablation = (data["ablation"]["spac_indomain_ablation_summary"].query("heldout_mouse == 'M003'")
                    .pivot(index="model", columns="intervention", values=metric))
        lines.extend([
            "### G. T10 amplitude-matched control",
            table(["Model", "Hard zero", "T10", "Relabeled T10", "T10 minus relabeled"],
                  ((name, ablation.loc[kind, "hard_zero"], ablation.loc[kind, "tcis"], null.loc[kind],
                    ablation.loc[kind, "tcis"] - null.loc[kind]) for kind, name in MODEL.items())),
            "One gene relabeling per locus preserves each sender's linear CP10k shift norm, target dose, sign "
            "and modeled LR membership. The comparison measures sensitivity to downstream gene identity.",
            "Source [Amplitude-matched control scores](spac_replication/gpu_indomain/mit_engaging/final_cpu_audit/t10_matched_shuffle.csv).",
        ])
        if "t10_matched_shuffle_by_detection" in data["final_audit"]:
            detected = data["final_audit"]["t10_matched_shuffle_by_detection"].query("target_tested")
            lines.extend([
                "T10 outscored the relabeled control for all models on the 19 loci that passed the target "
                f"RNA detection filter. The gain ranged from {detected.native_minus_relabeled.min():.3f} to "
                f"{detected.native_minus_relabeled.max():.3f}. The other 15 loci gave mixed results. "
                "[Scores by detection status](spac_replication/gpu_indomain/mit_engaging/final_cpu_audit/t10_matched_shuffle_by_detection.csv).",
            ])
    return lines


def write_summary(data):
    hippo, lung = data["hippo_ceiling"], data["spac_ceiling"]
    rows = [("Hippocampus", "15-NN, selected receiver pool", data["hippo_count"],
             f"{hippo.ash_reliability_tier.eq('high').sum()}/{len(hippo)}", hippo.rho_split.median())]
    for graph, name in RING.items():
        part = lung[lung.graph.eq(graph)]
        rows.append(("SPAC-seq", name, data["cohort"]["n_exact_matched_centers"],
                     f"{part.high.sum()}/{len(part)}", part.rho_split.median()))
    ceiling_table = table(["Tissue", "Ring", "Matched centers", "High-tier loci", "Median split ρ"], rows)

    columns = [*METRICS, "pct_ceiling_recovered"]
    hippo_ladder = table(SCORE_COLUMNS, ((MODEL[r.model], r.arm, *(getattr(r, c) for c in columns))
                                         for r in data["hippo"].itertuples()))
    t04 = data["hippo_t04"]
    baseline = ["global_mean", "receiver_type_mean", "systema_pan_centroid", "linear_ncem", "linear_cis_shift"]
    t04 = t04.loc[t04.model.isin(baseline) & t04.intervention.eq("hard_zero") &
                  t04.evaluation_scope.eq("primary_high")]
    assert t04.groupby("model").size().eq(12).all()
    t04 = t04.groupby("model")[["spearman_de_weighted", "spearman_systema", "ceiling_normalized_score"]].mean()
    hippo_rows = [(m, "Hard zero", t04.loc[m, "spearman_de_weighted"], t04.loc[m, "spearman_systema"],
                   None, t04.loc[m, "ceiling_normalized_score"] * 100) for m in baseline]
    audit = data["final_audit"]
    if "hippocampus_linear_cis_shift_mouse2" in audit:
        exact = audit["hippocampus_linear_cis_shift_mouse2"][columns].mean()
        hippo_rows[-1] = ("linear_cis_shift", "Hard zero, exact Mouse 2", *exact)
    hippo_baselines = table(SCORE_COLUMNS, hippo_rows)
    lung_transfer = table(SCORE_COLUMNS, ((MODEL.get(r.model, r.intervention), INTERVENTION[r.intervention]
                                         if r.model in MODEL else "Baseline", *(getattr(r, c) for c in columns))
                                        for r in data["transfer"].itertuples()))

    lr_scores = data["lr"]
    if "hippocampus_refspatialvae_lr_enrichment" in audit:
        lr_scores = pd.concat([lr_scores, audit["hippocampus_refspatialvae_lr_enrichment"]], ignore_index=True)
    lr_labels = {"hippocampus": "Hippocampus T09, 2,000 edges", "spac_frozen_transfer": "SPAC-seq frozen transfer",
                 "hippocampus_refspatialvae_followup": "Hippocampus T09 follow-up, 96 edges"}
    lr = table(["Analysis", "Model", "LR genes", "LR mass", "LR base rate", "Enrichment", "Permutation p"],
               ((lr_labels[r.tissue],
                 MODEL[r.model], f"{r.n_lr}/{r.n_features}", r.lr_mass, r.lr_base_rate,
                 f"{r.lr_enrichment:.4f}×", f"{r.permutation_p_upper:.6f}") for r in lr_scores.itertuples()))
    spectral = table(["SPAC-seq M003 profile", "Observed fraction", "Null mean", "Excess", "Permutation p"],
                     ((MODEL.get(r.model, "Measured receivers") if r.intervention == "hard_zero" else "Measured receivers",
                       r.macro_centered_fraction, r.macro_null_mean, r.macro_excess, r.macro_p_upper)
                      for r in [*data["spectral"].itertuples(), data["spectral_observed"]]))
    null = data["hippo_null"]["informative_pair_means"]
    sensitivity = data["hippo_null"]["full_cohort_rank_capped_sensitivity"]
    ident = table(["Hippocampus endpoint", "Metric", "Loci", "Spearman ρ", "Nominal p"],
                  ((r.endpoint, r.metric, r.n_loci, r.spearman, r.spearman_p) for r in data["id"].itertuples()))
    cis = data["cis"].set_index("locus").loc[["Gnas", "Dsg2", "Itgav", "Abca2", "Epha1", "Gpr35", "Gucy2c"]]
    active = set(data["strata"].locus)
    cis_table = table(["Locus", "In 34 high-tier loci", "Target passed detection filter", "Target log2FC", "Target FDR"],
                      ((locus, "Yes" if locus in active else "No", "Yes" if r.target_tested else "No",
                        r.target_lfc, r.target_fdr) for locus, r in cis.iterrows()))
    strata = data["strata"]
    sections = [
        "# Hippocampus and SPAC-seq paper tables",
        ("Includes the SPAC-seq M003 ablation ladder, three CONCERT folds, in-domain T07–T09 diagnostics, "
         "and train-control identifiability scores."
         if "spac_indomain_ablation_summary" in data["ablation"] else
         "Includes the trained SPAC-seq observational models, same-cohort CONCERT, and in-domain T07-T09 "
         "diagnostics. The SPAC-seq T10-T12 ablation stages are pending."
         if "indomain_summary" in data["indomain"] else
         "Interim results from frozen Hippocampus checkpoint transfer. SPAC-seq in-domain runs are pending."),
        "## Table 1 · Split-half reproducibility",
        ceiling_table,
        "The SPAC-seq ring comparison uses the same 602 centers for all three rings. Those include 420 centers for the "
        "34 scored loci, 72 non-targeting controls, and 110 centers from the remaining centering loci. Held-out mouse "
        "counts are 188 for M001, 188 for M002, and 226 for M003. Hippocampus tiers use the archived receiver-pool selection.",
        "Sources [Hippocampus ceilings](phase1_split_half_ceiling.csv), [Hippocampus matching audit](t02_ground_truth_audit.json), "
        "[SPAC-seq ring ceilings](spac_replication/cpu_followup/multiring_reliability.csv), "
        "and [SPAC-seq exact cohort counts](spac_replication/gpu_indomain/cohort_counts.csv).",
        "## Table 2 · Prediction benchmarks",
        "### Hippocampus T04 baselines, 12 primary loci",
        hippo_baselines,
        "The unmarked baseline rows summarize the archived animal-rotated hard-zero run and use the archived "
        "Systema correlations. Independent DE is shown where an exact Mouse 2 rescore is available. Expression-only hard zeroing "
        "leaves the mean baselines and the NCEM composition unchanged. The pan-guide centroid cancels under Systema centering.",
        "Sources [Phase 2 per-locus scores](phase2_zero_shot_metrics.csv) and [T04 fit audit](t04_baseline_fit_audit.json).",
        *(["Source [Exact Mouse 2 linear-cis scores](spac_replication/gpu_indomain/mit_engaging/final_cpu_audit/hippocampus_linear_cis_shift_mouse2.csv)."]
          if "hippocampus_linear_cis_shift_mouse2" in audit else []),
        "### Hippocampus Mouse 2 ablation, 12 primary loci",
        hippo_ladder,
        "The continuity DE-weighted panel included Mouse 2 in discovery. The all-gene and out-of-mouse columns give "
        "the selection-independent checks. Oracle arms inject observed sender RNA. Ceiling percentages use the "
        "estimated correlation ceiling, so values over 100% are possible.",
        "Sources [Hippocampus ablation summary](phase4_ablation_summary.csv) and [per-locus scores](phase4_ablation_ladder.csv).",
        "### SPAC-seq M003 frozen transfer, 41 high-tier addressable loci",
        lung_transfer,
        "The archived transfer rows use an M001/M002 discovery DE panel for both the weighted and unweighted DE scores. "
        "This 41-locus M003 transfer analysis uses its own support and all-receiver ceilings. The 34-locus "
        "in-domain benchmark uses the 602-center joint-ring cohort and the 2,787-gene panel.",
        "Sources [Frozen-transfer summary](spac_replication/transport_summary.csv), "
        "[frozen-transfer scope](spac_replication/completion_audit.json), "
        "and [in-domain scoring definitions](spac_replication/gpu_indomain/scoring_contract.json).",
        *engaging_tables(data),
        "## Table 3 · Mechanistic diagnostics",
        "### A. Oracle-Cis and the target RNA assay",
        "Table 2 gives the hard-zero, full-oracle, and secretome-oracle contrasts on all three metrics. In the "
        f"34-locus SPAC-seq cohort, {strata.target_tested.sum()} target transcripts passed the cis detection filter. "
        f"The pinned LIANA annotation flags {strata.direct_surface_or_ligand.sum()} direct surface/ligand targets and "
        f"{strata.strict_intracellular.sum()} strict intracellular targets. "
        "Target RNA levels do not measure protein function. Gnas increased in the archived cis test. The Itgav "
        "estimate was positive with weak statistical support. Dsg2 and Abca2 missed the detection filter. "
        "The low-detection large negative estimates for Epha1, Gpr35, and Gucy2c are sensitive to the pseudocount.",
        cis_table,
        "Sources [SPAC-seq cis tests](spac_replication/cpu_followup/cis_summary.csv) and "
        "[in-domain target strata](spac_replication/gpu_indomain/target_strata.csv).",
        "### B. Permutation-null-corrected macro energy",
        "The Hippocampus permutation-null estimate fell from "
        f"{100 * null['rho_macro_excess_vanilla']:.3f}% to {100 * null['rho_macro_excess_t11']:.3f}% "
        "on 27 informative model/locus pairs. The exact-null cross-check for those pairs fell short of the 50% "
        "target. The rank-capped 36-pair sensitivity estimated "
        f"a {100 * sensitivity['relative_excess_reduction']:.2f}% decline. The all-locus gate remains inconclusive. "
        "SPAC-seq frozen-transfer estimates below use 200 within-locus center-coordinate permutations.",
        spectral,
        "Sources [Hippocampus T11 permutation audit](phase4_cpu_audits/t11_null_corrected_gate.json) "
        "and [SPAC-seq spectral summary](spac_replication/cpu_followup/spectral_summary.csv).",
        "### C. Cross-cell Jacobian enrichment",
        lr,
        "Enrichment is squared-Frobenius LR mass divided by the exact LR frequency in the modeled input panel. "
        "The p-values use 10,000 gene-label permutations of the same LR set size. They quantify concentration "
        "relative to random labels under this null. Hippocampus and frozen SPAC-seq used different sampled edges and output panels.",
        "Source [Base-rate-normalized Jacobians](spac_replication/gpu_indomain/lr_enrichment_reference.csv).",
        *(["The RefSpatialVAE follow-up uses a deterministic 96-edge subset of the original Hippocampus sample "
           "and the full 28,990-gene decoder. [RefSpatialVAE exact CPU Jacobians](spac_replication/gpu_indomain/mit_engaging/final_cpu_audit/hippocampus_refspatialvae_lr_enrichment.csv)."]
          if "hippocampus_refspatialvae_lr_enrichment" in audit else []),
        "### D. Observational identifiability",
        ident,
        "The Hippocampus score uses clean training controls and combines within-subtype expression variance with "
        "ligand covariance. The locked non-TF cis analysis estimated 50.6% sign agreement. SPAC-seq in-domain " +
        ("identifiability correlations are shown in Section F." if "spac_indomain_ablation_summary" in data["ablation"]
         else "identifiability and its correlation with predictive performance remain pending."),
        "Sources [Hippocampus identifiability scores](phase4_identifiability_score.csv), "
        "[correlations](phase4_identifiability_correlations.csv), "
        "and [locked cis validation](phase4_cpu_audits/t10_cis_validation.csv).",
        *engaging_diagnostics(data),
    ]
    (OUT / "paper_tables_summary.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def write_figures(data):
    FIGURES.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                         "axes.labelcolor": "#293747", "text.color": "#182536", "grid.alpha": .25})
    cohort, ring = data["cohort"], data["spac_ceiling"]
    fig, ax = plt.subplots(figsize=(6.5, 3.15), layout="constrained")
    bars = [int(ring.loc[ring.graph.eq(key), "high"].sum()) for key in RING]
    ax.barh(list(RING.values()), bars, color=[BLUE, TEAL, "#5FA49D"], height=.55)
    for i, n in enumerate(bars):
        ax.text(n + .6, i, f"{n}/41", va="center", weight="bold")
    ax.invert_yaxis()
    ax.set(xlim=(0, 42), xlabel="Loci meeting the high-reproducibility tier",
           title=f"SPAC-seq ring reproducibility, {cohort['n_exact_matched_centers']} common centers")
    ax.grid(axis="x")
    fig.savefig(FIGURES / "spac_ring_reproducibility.pdf")
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(8.8, 3.45), layout="constrained", sharey=True)
    x = np.arange(len(MODEL))
    for ax, metric, label in zip(axs, METRICS, SCORE_COLUMNS[2:5]):
        for j, (arm, color) in enumerate(zip(("hard_zero", "oracle_full", "oracle_secretome"), (GRAY, BLUE, TEAL))):
            subset = data["transfer"].query("intervention == @arm").set_index("model")
            ax.bar(x + (j - 1) * .24, subset.loc[list(MODEL), metric], width=.22, color=color,
                   label=INTERVENTION[arm])
        ax.set(xticks=x, xticklabels=["MLP", "GAT", "RefVAE"], ylim=(0, .74), title=label)
        ax.grid(axis="y")
    axs[0].set_ylabel("Mean Spearman correlation")
    axs[0].legend(loc="upper left", frameon=False, fontsize=7)
    fig.suptitle("SPAC-seq frozen Hippocampus checkpoint transfer, 41 loci in M003", fontweight="bold")
    fig.savefig(FIGURES / "spac_frozen_transfer_oracle.pdf")
    plt.close(fig)

    fig, (ax, other) = plt.subplots(1, 2, figsize=(9.2, 3.5), layout="constrained")
    values = data["spectral"].set_index("model").loc[list(MODEL), "macro_excess"].to_list()
    values.append(data["spectral_observed"].macro_excess)
    labels = ["MLP", "GAT", "RefVAE", "Measured"]
    ax.barh(labels, np.asarray(values) * 100, color=[TEAL, TEAL, TEAL, GOLD], height=.55)
    ax.invert_yaxis()
    ax.axvline(0, c=GRAY, lw=.9)
    ax.set(xlabel="Centered macro energy above null (pp)", title="A  SPAC-seq frozen transfer", xlim=(-2.2, 10))
    lr = data["lr"].pivot(index="model", columns="tissue", values="lr_enrichment").loc[list(MODEL)]
    for j, (name, label, color) in enumerate((("hippocampus", "Hippocampus T09", BLUE),
                                              ("spac_frozen_transfer", "SPAC-seq frozen transfer", TEAL))):
        other.bar(x + (j - .5) * .32, lr[name], width=.29, label=label, color=color)
    other.set(xticks=x, xticklabels=labels[:3], ylabel="LR mass / panel LR frequency",
              title="B  Jacobian enrichment", ylim=(0, 2.9))
    other.axhline(1, c=GRAY, lw=.9, ls="--")
    other.legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(FIGURES / "spac_frozen_transfer_diagnostics.pdf")
    plt.close(fig)


def write_indomain_figure(data):
    summary = data["indomain"].get("indomain_summary")
    if summary is None:
        return
    FIGURES.mkdir(exist_ok=True, parents=True)
    primary = summary.loc[summary.heldout_mouse.eq("M003")].set_index(["intervention", "model"])
    arms = (("hard_zero", GRAY), ("oracle_full", BLUE), ("oracle_secretome", TEAL))
    metrics = (("all_gene_systema_rho", "All-gene Systema"), ("out_of_mouse_de_rho", "Out-of-mouse DE"))
    positions = np.arange(len(MODEL))
    with plt.rc_context({"pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True}):
        fig, axes = plt.subplots(1, 2, figsize=(7.9, 3.15), layout="constrained", sharey=True)
        for ax, (metric, title) in zip(axes, metrics):
            for j, (arm, color) in enumerate(arms):
                values = primary.loc[arm, metric].reindex(MODEL)
                ax.bar(positions + (j - 1) * .24, values, width=.21, color=color, label=INTERVENTION[arm])
            supervised = primary.loc[("supervised_seen_perturbation_unseen_mouse", "concert"), metric]
            ax.axhline(supervised, color=GOLD, linewidth=1.25, linestyle="--", label="Supervised CONCERT")
            ax.set(xticks=positions, xticklabels=list(MODEL.values()), title=title,
                   ylim=(0, .27), yticks=np.arange(0, .26, .05))
            ax.grid(axis="y", alpha=.23)
        axes[0].set_ylabel("Mean Spearman correlation")
        fig.suptitle("SPAC-seq in-domain benchmark | M003, 34 loci", fontweight="bold")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
        fig.savefig(FIGURES / "spac_indomain_engaging.pdf")
        plt.close(fig)


def write_indomain_ablation_figure(data):
    summary = data["ablation"].get("spac_indomain_ablation_summary")
    if summary is None:
        return
    FIGURES.mkdir(exist_ok=True, parents=True)
    part = summary.loc[summary.heldout_mouse.eq("M003")].set_index(["model", "intervention"])
    arms = ("hard_zero", "tcis", "t11_tcis", "t12a_tcis", "t12b_tcis", "oracle_full", "oracle_secretome")
    labels = ("Vanilla", "+ T_cis", "+ Macro", "+ LR mask", "+ LR decay", "Oracle full", "Oracle LR")
    metrics = (("all_gene_systema_rho", "All-gene Systema ρ"),
               ("out_of_mouse_de_rho", "Out-of-mouse DE ρ"))
    with plt.rc_context({"pdf.fonttype": 42, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True}):
        fig, axes = plt.subplots(2, 1, figsize=(7.8, 4.9), layout="constrained", sharex=True)
        for ax, (metric, title) in zip(axes, metrics):
            for (kind, name), color in zip(MODEL.items(), (BLUE, TEAL, "#913C59")):
                values = part.loc[kind, metric].reindex(arms).to_numpy()
                offset = {"cellina_mlp": -.075, "cellina_gat": 0., "refspatialvae": .075}[kind]
                xx = np.arange(len(arms)) + offset
                ax.plot(xx[:3], values[:3], "o-", color=color, lw=1.4, ms=4, label=name)
                ax.plot(xx[[2, 3]], values[[2, 3]], "o-", color=color, lw=1.25, ms=4)
                ax.plot(xx[[2, 4]], values[[2, 4]], "o--", color=color, lw=1.25, ms=4)
                ax.scatter(xx[5:], values[5:], s=20, facecolors="white", edgecolors=color, zorder=3)
            supervised = part.loc[("concert", "supervised_seen_perturbation_unseen_mouse"), metric]
            ax.axhline(supervised, color=GOLD, lw=1.2, ls=":", label="Supervised CONCERT")
            ax.set_ylabel(title)
            ax.axvspan(4.55, 6.48, color="#eef2f6", zorder=-1)
            ax.grid(axis="y", alpha=.2)
            ax.set_xlim(-.4, 6.45)
        axes[-1].set_xticks(np.arange(len(arms)), labels)
        fig.suptitle("SPAC-seq ablation | M003, 34 loci", fontweight="bold")
        handles, legend = axes[0].get_legend_handles_labels()
        fig.legend(handles, legend, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
        fig.savefig(FIGURES / "spac_indomain_ablation.pdf", bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)


if __name__ == "__main__":
    results = load()
    write_figures(results)
    write_indomain_figure(results)
    write_indomain_ablation_figure(results)
    write_summary(results)
