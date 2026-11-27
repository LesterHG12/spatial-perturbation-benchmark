# Hippocampus and SPAC-seq paper tables

Includes the SPAC-seq M003 ablation ladder, three CONCERT folds, in-domain T07–T09 diagnostics, and train-control identifiability scores.

## Table 1 · Split-half reproducibility

| Tissue | Ring | Matched centers | High-tier loci | Median split ρ |
| --- | --- | --- | --- | --- |
| Hippocampus | 15-NN, selected receiver pool | 1807 | 12/17 | 0.1385 |
| SPAC-seq | 15-NN | 602 | 34/41 | 0.2100 |
| SPAC-seq | 0-25 µm | 602 | 20/41 | 0.1280 |
| SPAC-seq | 25-80 µm | 602 | 24/41 | 0.1424 |

The SPAC-seq ring comparison uses the same 602 centers for all three rings. Those include 420 centers for the 34 scored loci, 72 non-targeting controls, and 110 centers from the remaining centering loci. Held-out mouse counts are 188 for M001, 188 for M002, and 226 for M003. Hippocampus tiers use the archived receiver-pool selection.

Sources [Hippocampus ceilings](phase1_split_half_ceiling.csv), [Hippocampus matching audit](t02_ground_truth_audit.json), [SPAC-seq ring ceilings](spac_replication/cpu_followup/multiring_reliability.csv), and [SPAC-seq exact cohort counts](spac_replication/gpu_indomain/cohort_counts.csv).

## Table 2 · Prediction benchmarks

### Hippocampus T04 baselines, 12 primary loci

| Model | Arm | DE-weighted ρ | All-gene ρ | Out-of-mouse DE ρ | % ceiling |
| --- | --- | --- | --- | --- | --- |
| global_mean | Hard zero | 0.0000 | 0.0000 | — | 0.0000 |
| receiver_type_mean | Hard zero | 0.0000 | 0.0000 | — | 0.0000 |
| systema_pan_centroid | Hard zero | 0.0000 | 0.0000 | — | 0.0000 |
| linear_ncem | Hard zero | 0.0000 | 0.0000 | — | 0.0000 |
| linear_cis_shift | Hard zero, exact Mouse 2 | 0.5117 | 0.2714 | 0.2312 | 84.4441 |

The unmarked baseline rows summarize the archived animal-rotated hard-zero run and use the archived Systema correlations. Independent DE is shown where an exact Mouse 2 rescore is available. Expression-only hard zeroing leaves the mean baselines and the NCEM composition unchanged. The pan-guide centroid cancels under Systema centering.

Sources [Phase 2 per-locus scores](phase2_zero_shot_metrics.csv) and [T04 fit audit](t04_baseline_fit_audit.json).

Source [Exact Mouse 2 linear-cis scores](spac_replication/gpu_indomain/mit_engaging/final_cpu_audit/hippocampus_linear_cis_shift_mouse2.csv).

### Hippocampus Mouse 2 ablation, 12 primary loci

| Model | Arm | DE-weighted ρ | All-gene ρ | Out-of-mouse DE ρ | % ceiling |
| --- | --- | --- | --- | --- | --- |
| Cellina GAT | Vanilla | 0.4836 | 0.1862 | 0.1651 | 79.3474 |
| Cellina MLP | Vanilla | 0.3215 | 0.2058 | 0.1755 | 51.8282 |
| RefSpatialVAE | Vanilla | 0.3100 | 0.1245 | 0.1111 | 50.5829 |
| Cellina GAT | T_cis | 0.4914 | 0.1820 | 0.1597 | 80.5211 |
| Cellina MLP | T_cis | 0.3228 | 0.2059 | 0.1757 | 52.1500 |
| RefSpatialVAE | T_cis | 0.3235 | 0.1298 | 0.1114 | 53.0696 |
| Cellina GAT | T11 | 0.3692 | 0.1900 | 0.1865 | 61.1747 |
| Cellina MLP | T11 | 0.4238 | 0.1914 | 0.1681 | 70.3798 |
| RefSpatialVAE | T11 | 0.2547 | 0.1526 | 0.1452 | 41.9724 |
| Cellina GAT | T12a | 0.4329 | 0.1305 | 0.1244 | 71.6514 |
| Cellina MLP | T12a | 0.3761 | 0.1263 | 0.1253 | 61.2728 |
| RefSpatialVAE | T12a | 0.5418 | 0.1880 | 0.1595 | 90.7497 |
| Cellina MLP | T12b | 0.2428 | 0.1586 | 0.1488 | 40.7472 |
| RefSpatialVAE | T12b | 0.2824 | 0.2123 | 0.1894 | 48.3297 |
| Cellina GAT | Oracle Full | 0.6100 | 0.3410 | 0.3021 | 101.9898 |
| Cellina MLP | Oracle Full | 0.5344 | 0.3387 | 0.2842 | 90.2918 |
| RefSpatialVAE | Oracle Full | 0.5853 | 0.3179 | 0.2860 | 99.1767 |
| Cellina GAT | Oracle Secretome | 0.6235 | 0.3265 | 0.2837 | 104.2974 |
| Cellina MLP | Oracle Secretome | 0.5445 | 0.3304 | 0.2812 | 91.7365 |
| RefSpatialVAE | Oracle Secretome | 0.5747 | 0.3108 | 0.2955 | 97.0721 |

The continuity DE-weighted panel included Mouse 2 in discovery. The all-gene and out-of-mouse columns give the selection-independent checks. Oracle arms inject observed sender RNA. Ceiling percentages use the estimated correlation ceiling, so values over 100% are possible.

Sources [Hippocampus ablation summary](phase4_ablation_summary.csv) and [per-locus scores](phase4_ablation_ladder.csv).

### SPAC-seq M003 frozen transfer, 41 high-tier addressable loci

| Model | Arm | DE-weighted ρ | All-gene ρ | Out-of-mouse DE ρ | % ceiling |
| --- | --- | --- | --- | --- | --- |
| Cellina GAT | Hard zero | 0.2190 | 0.0915 | 0.2195 | 33.6214 |
| Cellina GAT | LIANA mask + hard zero | 0.1570 | 0.0575 | 0.1567 | 24.5117 |
| Cellina GAT | LIANA mask + Oracle | 0.4347 | 0.1848 | 0.4350 | 67.0460 |
| Cellina GAT | Oracle Full | 0.5159 | 0.2114 | 0.5164 | 79.4149 |
| Cellina GAT | Oracle Secretome | 0.5300 | 0.2187 | 0.5309 | 81.2178 |
| Cellina MLP | Hard zero | 0.1467 | 0.0590 | 0.1499 | 22.1811 |
| Cellina MLP | LIANA mask + hard zero | 0.0853 | 0.0311 | 0.0868 | 12.3711 |
| Cellina MLP | LIANA mask + Oracle | 0.5380 | 0.2502 | 0.5400 | 83.3736 |
| Cellina MLP | Oracle Full | 0.5392 | 0.2377 | 0.5412 | 83.5457 |
| Cellina MLP | Oracle Secretome | 0.5500 | 0.2597 | 0.5526 | 85.2125 |
| RefSpatialVAE | Hard zero | 0.1503 | 0.0551 | 0.1514 | 22.8104 |
| RefSpatialVAE | LIANA mask + hard zero | 0.1112 | 0.0510 | 0.1108 | 16.9027 |
| RefSpatialVAE | LIANA mask + Oracle | 0.4643 | 0.1850 | 0.4627 | 72.0819 |
| RefSpatialVAE | Oracle Full | 0.4733 | 0.1926 | 0.4721 | 73.5793 |
| RefSpatialVAE | Oracle Secretome | 0.4918 | 0.2052 | 0.4905 | 76.1996 |
| global_mean | Baseline | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| linear_ncem | Baseline | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| receiver_type_mean | Baseline | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| systema_pan_centroid | Baseline | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

The archived transfer rows use an M001/M002 discovery DE panel for both the weighted and unweighted DE scores. This 41-locus M003 transfer analysis uses its own support and all-receiver ceilings. The 34-locus in-domain benchmark uses the 602-center joint-ring cohort and the 2,787-gene panel.

Sources [Frozen-transfer summary](spac_replication/transport_summary.csv), [frozen-transfer scope](spac_replication/completion_audit.json), and [in-domain scoring definitions](spac_replication/gpu_indomain/scoring_contract.json).

### SPAC-seq in-domain benchmark, 34 high-tier loci

All three observational checkpoints use M003 as the held-out mouse. CONCERT uses three mouse-held-out folds covering all 602 matched centers. Its M003 fold shares the 226 matched centers used by the observational models, of which 162 contribute to the 34 scored loci. All comparisons use the 2,787-gene panel.

| Held-out mouse | Model | Arm | DE-weighted ρ | All-gene ρ | Out-of-mouse DE ρ | % ceiling |
| --- | --- | --- | --- | --- | --- | --- |
| M001 | CONCERT | Seen guide / unseen mouse | -0.0118 | 0.0778 | -0.0290 | -1.1796 |
| M002 | CONCERT | Seen guide / unseen mouse | -0.0414 | 0.0808 | -0.0414 | -6.5351 |
| M003 | Cellina GAT | Hard zero | -0.1413 | 0.0357 | 0.1260 | -23.7152 |
| M003 | Cellina GAT | + T_cis | -0.1018 | 0.0509 | 0.1912 | -18.0531 |
| M003 | Cellina GAT | + Macro head | -0.1142 | 0.0506 | 0.1958 | -20.4088 |
| M003 | Cellina GAT | + LR mask | -0.1675 | 0.0593 | 0.1843 | -27.6610 |
| M003 | Cellina GAT | + Biophysical LR adapter | -0.0180 | 0.0535 | 0.2458 | -3.4044 |
| M003 | Cellina GAT | Oracle Full | -0.0202 | 0.1074 | 0.2290 | -3.8004 |
| M003 | Cellina GAT | Oracle Secretome | -0.0411 | 0.0896 | 0.1935 | -7.6253 |
| M003 | Cellina MLP | Hard zero | -0.0615 | 0.0832 | 0.2324 | -11.8417 |
| M003 | Cellina MLP | + T_cis | -0.0006 | 0.1020 | 0.2602 | -1.8616 |
| M003 | Cellina MLP | + Macro head | -0.0470 | 0.0925 | 0.2196 | -9.0078 |
| M003 | Cellina MLP | + LR mask | -0.0196 | 0.0963 | 0.2344 | -3.8000 |
| M003 | Cellina MLP | + Biophysical LR adapter | -0.0918 | 0.0752 | 0.1677 | -15.5448 |
| M003 | Cellina MLP | Oracle Full | -0.0080 | 0.1219 | 0.2452 | 0.8730 |
| M003 | Cellina MLP | Oracle Secretome | 0.0109 | 0.1147 | 0.2282 | 3.7081 |
| M003 | CONCERT | Seen guide / unseen mouse | -0.0512 | 0.0565 | 0.0451 | -7.4464 |
| M003 | global_mean | T04 expression-only null | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| M003 | linear_ncem | T04 expression-only null | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| M003 | receiver_type_mean | T04 expression-only null | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| M003 | RefSpatialVAE | Hard zero | -0.1267 | 0.0627 | 0.1730 | -20.4443 |
| M003 | RefSpatialVAE | + T_cis | -0.0380 | 0.0904 | 0.2465 | -6.3528 |
| M003 | RefSpatialVAE | + Macro head | 0.0246 | 0.0947 | 0.2693 | 3.3140 |
| M003 | RefSpatialVAE | + LR mask | 0.0354 | 0.0697 | 0.2409 | 5.3270 |
| M003 | RefSpatialVAE | + Biophysical LR adapter | -0.0166 | 0.0744 | 0.2346 | -2.5063 |
| M003 | RefSpatialVAE | Oracle Full | -0.0478 | 0.1081 | 0.2368 | -6.3901 |
| M003 | RefSpatialVAE | Oracle Secretome | -0.0110 | 0.1019 | 0.2246 | -1.4817 |
| M003 | systema_pan_centroid | T04 expression-only null | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

The all-gene column includes genes detected in the two other mice. The out-of-mouse DE column uses the top 200 genes per locus from those mice. The continuity DE-weighted column uses all three mice for discovery. The reported correlations average loci equally. Oracle arms use measured sender RNA. The CONCERT adapter uses the native SPAC-seq model with its paracrine head, relative ring coordinates, and matched control context for basal inference.

Sources [In-domain scores](spac_replication/gpu_indomain/mit_engaging/analysis/indomain_benchmark.csv), [score parity](spac_replication/gpu_indomain/mit_engaging/analysis/score_parity_audit.json), [checkpoint audit](spac_replication/gpu_indomain/mit_engaging/results_import_audit.json), and [benchmark figure](paper_figures/spac_replication/spac_indomain_engaging.pdf).

Every observational arm, including vanilla and Oracle, was scored from CPU inference. The CONCERT reference uses the Engaging predictions. The SPAC-seq T11 variant trains a graph-conditioned head on cached clean-control features and keeps the Engaging backbones frozen. T12a and T12b both branch from T11. T12a applies the subtype-smoothed LR mask at inference. T12b learns distance-decay weights from clean-control spatial posterior means. The Oracle arms use the vanilla backbones with measured sender RNA.

Same-cohort T04 null predictions are zero shifts because the mean and composition inputs stay fixed during expression-only intervention, and Systema removes the pan-guide centroid.

Sources [Full SPAC-seq ladder](spac_replication/gpu_indomain/mit_engaging/ablation/spac_indomain_ablation_ladder.csv), [method audit](spac_replication/gpu_indomain/mit_engaging/ablation/t10_t12_audit.json), and [ablation figure](paper_figures/spac_replication/spac_indomain_ablation.pdf).

The three-mouse and independent panels share 96 of 200 genes per locus on average. For Oracle Full, mean frozen-panel ρ is 0.383 before Systema, -0.025 after Systema, and -0.005 after also making the weights uniform. Using the independent gene set gives 0.237 after Systema. The frozen transfer weighted and unweighted DE scores both use the same two-mouse discovery genes. The in-domain figure shows the two metrics whose gene sets exclude M003.

Source [Scoring-panel decomposition](spac_replication/gpu_indomain/mit_engaging/final_cpu_audit/panel_decomposition.csv).

CONCERT computes perturbed minus control. Its mean out-of-mouse DE ρ is 0.263 before Systema and 0.045 after. The counter-sign sensitivity gives 0.576 and changes the number of clipped means on the DE panel from 3,311 to 137 out of 6,800. The table reports the original directed contrast.

Source [CONCERT sign and clipping audit](spac_replication/gpu_indomain/mit_engaging/final_cpu_audit/concert_sign.csv).

CPU checkpoint replay matched the sign of 100.0% of 454,506 comparable center–gene deltas above 0.001 CP10k in both runs. [Checkpoint replay](spac_replication/gpu_indomain/mit_engaging/final_cpu_audit/concert_checkpoint_replay.json).

## Table 3 · Mechanistic diagnostics

### A. Oracle-Cis and the target RNA assay

Table 2 gives the hard-zero, full-oracle, and secretome-oracle contrasts on all three metrics. In the 34-locus SPAC-seq cohort, 19 target transcripts passed the cis detection filter. The pinned LIANA annotation flags 25 direct surface/ligand targets and 4 strict intracellular targets. Target RNA levels do not measure protein function. Gnas increased in the archived cis test. The Itgav estimate was positive with weak statistical support. Dsg2 and Abca2 missed the detection filter. The low-detection large negative estimates for Epha1, Gpr35, and Gucy2c are sensitive to the pseudocount.

| Locus | In 34 high-tier loci | Target passed detection filter | Target log2FC | Target FDR |
| --- | --- | --- | --- | --- |
| Gnas | No | Yes | 0.1771 | 0.0000 |
| Dsg2 | Yes | No | 0.2319 | — |
| Itgav | No | Yes | 0.1427 | 0.8835 |
| Abca2 | Yes | No | 0.8259 | — |
| Epha1 | Yes | No | -15.9336 | — |
| Gpr35 | Yes | No | -17.5350 | — |
| Gucy2c | Yes | No | -12.0106 | — |

Sources [SPAC-seq cis tests](spac_replication/cpu_followup/cis_summary.csv) and [in-domain target strata](spac_replication/gpu_indomain/target_strata.csv).

### B. Permutation-null-corrected macro energy

The Hippocampus permutation-null estimate fell from 1.467% to 0.724% on 27 informative model/locus pairs. The exact-null cross-check for those pairs fell short of the 50% target. The rank-capped 36-pair sensitivity estimated a 55.75% decline. The all-locus gate remains inconclusive. SPAC-seq frozen-transfer estimates below use 200 within-locus center-coordinate permutations.

| SPAC-seq M003 profile | Observed fraction | Null mean | Excess | Permutation p |
| --- | --- | --- | --- | --- |
| Cellina MLP | 0.1222 | 0.1279 | -0.0057 | 0.5473 |
| Cellina GAT | 0.0986 | 0.1020 | -0.0034 | 0.5473 |
| RefSpatialVAE | 0.1744 | 0.0981 | 0.0764 | 0.0299 |
| Measured receivers | 0.1755 | 0.0921 | 0.0834 | 0.0050 |

Sources [Hippocampus T11 permutation audit](phase4_cpu_audits/t11_null_corrected_gate.json) and [SPAC-seq spectral summary](spac_replication/cpu_followup/spectral_summary.csv).

### C. Cross-cell Jacobian enrichment

| Analysis | Model | LR genes | LR mass | LR base rate | Enrichment | Permutation p |
| --- | --- | --- | --- | --- | --- | --- |
| Hippocampus T09, 2,000 edges | Cellina MLP | 1132/3045 | 0.6951 | 0.3718 | 1.8699× | 0.000100 |
| Hippocampus T09, 2,000 edges | Cellina GAT | 1132/3045 | 0.7801 | 0.3718 | 2.0983× | 0.000100 |
| SPAC-seq frozen transfer | Cellina MLP | 1117/2787 | 0.7232 | 0.4008 | 1.8045× | 0.000100 |
| SPAC-seq frozen transfer | Cellina GAT | 1117/2787 | 0.7584 | 0.4008 | 1.8922× | 0.000100 |
| SPAC-seq frozen transfer | RefSpatialVAE | 1117/2787 | 0.6790 | 0.4008 | 1.6941× | 0.000100 |
| Hippocampus T09 follow-up, 96 edges | RefSpatialVAE | 1132/3045 | 0.6416 | 0.3718 | 1.7258× | 0.000100 |

Enrichment is squared-Frobenius LR mass divided by the exact LR frequency in the modeled input panel. The p-values use 10,000 gene-label permutations of the same LR set size. They quantify concentration relative to random labels under this null. Hippocampus and frozen SPAC-seq used different sampled edges and output panels.

Source [Base-rate-normalized Jacobians](spac_replication/gpu_indomain/lr_enrichment_reference.csv).

The RefSpatialVAE follow-up uses a deterministic 96-edge subset of the original Hippocampus sample and the full 28,990-gene decoder. [RefSpatialVAE exact CPU Jacobians](spac_replication/gpu_indomain/mit_engaging/final_cpu_audit/hippocampus_refspatialvae_lr_enrichment.csv).

### D. Observational identifiability

| Hippocampus endpoint | Metric | Loci | Spearman ρ | Nominal p |
| --- | --- | --- | --- | --- |
| naive | de_weighted_primary | 17 | 0.2549 | 0.3235 |
| oracle_full_gap | de_weighted_primary | 17 | -0.0490 | 0.8518 |
| oracle_secretome_gap | de_weighted_primary | 17 | -0.0711 | 0.7863 |
| naive | all_gene_systema_rho | 17 | 0.5221 | 0.0316 |
| oracle_full_gap | all_gene_systema_rho | 17 | -0.5833 | 0.0140 |
| oracle_secretome_gap | all_gene_systema_rho | 17 | -0.6471 | 0.0050 |
| naive | out_of_mouse_de_rho | 17 | 0.4314 | 0.0838 |
| oracle_full_gap | out_of_mouse_de_rho | 17 | -0.6103 | 0.0093 |
| oracle_secretome_gap | out_of_mouse_de_rho | 17 | -0.5368 | 0.0263 |

The Hippocampus score uses clean training controls and combines within-subtype expression variance with ligand covariance. The locked non-TF cis analysis estimated 50.6% sign agreement. SPAC-seq in-domain identifiability correlations are shown in Section F.

Sources [Hippocampus identifiability scores](phase4_identifiability_score.csv), [correlations](phase4_identifiability_correlations.csv), and [locked cis validation](phase4_cpu_audits/t10_cis_validation.csv).

### E. SPAC-seq in-domain mechanistic diagnostics, M003

| Profile | Macro energy | Permutation null | Excess | Upper-tail p |
| --- | --- | --- | --- | --- |
| Measured receiver shift | 0.2035 | 0.1349 | 0.0686 | 0.0149 |
| Cellina MLP | 0.2208 | 0.1622 | 0.0586 | 0.1294 |
| Cellina GAT | 0.1767 | 0.1298 | 0.0469 | 0.1294 |
| RefSpatialVAE | 0.1432 | 0.1132 | 0.0300 | 0.1095 |

Macro energy is pooled over 162 high-tier M003 centers and corrected using 200 coordinate permutations within loci. The full RFF basis saturated all individual 34-locus tests. The rank-capped sensitivity therefore reports the subset with enough centers and nonzero shifts.

| Model | LR mass | LR base rate | Enrichment | Permutation p |
| --- | --- | --- | --- | --- |
| Cellina MLP | 0.5415 | 0.4008 | 1.3512× | 0.000100 |
| Cellina GAT | 0.6382 | 0.4008 | 1.5924× | 0.000100 |
| RefSpatialVAE | 0.5855 | 0.4008 | 1.4607× | 0.000100 |

Each in-domain Jacobian estimate uses 96 clean, guide-negative receiver-sender edges on M003 and the same 1,117 / 2,787 input-feature base rate. The permutation test compares gene sets of that same size.

Sources [Oracle-Cis strata](spac_replication/gpu_indomain/mit_engaging/analysis/t07_oracle_strata.csv), [pooled spectral results](spac_replication/gpu_indomain/mit_engaging/analysis/t08_macro_pooled.csv), [per-locus spectral results](spac_replication/gpu_indomain/mit_engaging/analysis/t08_macro_per_locus.csv), and [Jacobian enrichment](spac_replication/gpu_indomain/mit_engaging/analysis/t09_indomain_jacobian.csv).

### F. SPAC-seq cis validation, macro adaptation and identifiability

The matched M003 cis audit includes 41 targeting loci, with an estimable downstream cis rank correlation for 26. The results compare predicted and measured non-source gene changes against the same ten control sender profiles per center.

| Model | T10 macro excess | T11 + T10 macro excess | Difference (pp) |
| --- | --- | --- | --- |
| Cellina GAT | -0.0024 | -0.0325 | -3.0073 |
| Cellina MLP | 0.0601 | 0.0076 | -5.2409 |
| RefSpatialVAE | 0.0213 | 0.0090 | -1.2356 |

Macro excess subtracts a 200-permutation within-locus coordinate null. Each row uses the same 162 high-tier centers on M003. The run also reports the paired hard-zero comparison and rank-capped per-locus sensitivity. Exact cross-cell Jacobian checks use 12 clean M003 edges per model and variant. This checks routing through the configured LR channels.

| SPAC-seq endpoint | Metric | Loci | Spearman ρ | Nominal p |
| --- | --- | --- | --- | --- |
| naive | all_gene_systema_rho | 34 | 0.4112 | 0.0157 |
| oracle_gap | all_gene_systema_rho | 34 | -0.3384 | 0.0503 |
| naive | out_of_mouse_de_rho | 34 | 0.3775 | 0.0277 |
| oracle_gap | out_of_mouse_de_rho | 34 | -0.3943 | 0.0210 |

Sources [Cis validation](spac_replication/gpu_indomain/mit_engaging/ablation/t10_cis_validation.csv), [macro excess](spac_replication/gpu_indomain/mit_engaging/ablation/t11_macro_summary.csv), [LR routing](spac_replication/gpu_indomain/mit_engaging/ablation/t12_lr_routing_summary.csv), and [identifiability scores](spac_replication/gpu_indomain/mit_engaging/ablation/spac_identifiability.csv).

### G. T10 amplitude-matched control

| Model | Hard zero | T10 | Relabeled T10 | T10 minus relabeled |
| --- | --- | --- | --- | --- |
| Cellina MLP | 0.2324 | 0.2602 | 0.2162 | 0.0440 |
| Cellina GAT | 0.1260 | 0.1912 | 0.1641 | 0.0271 |
| RefSpatialVAE | 0.1730 | 0.2465 | 0.1771 | 0.0694 |

One gene relabeling per locus preserves each sender's linear CP10k shift norm, target dose, sign and modeled LR membership. The comparison measures sensitivity to downstream gene identity.

Source [Amplitude-matched control scores](spac_replication/gpu_indomain/mit_engaging/final_cpu_audit/t10_matched_shuffle.csv).

T10 outscored the relabeled control for all models on the 19 loci that passed the target RNA detection filter. The gain ranged from 0.058 to 0.127. The other 15 loci gave mixed results. [Scores by detection status](spac_replication/gpu_indomain/mit_engaging/final_cpu_audit/t10_matched_shuffle_by_detection.csv).
