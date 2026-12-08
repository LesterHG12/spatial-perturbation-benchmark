# D1–D8 Pre-Registered Diagnostic Verdict Board & Summary

## Four Connected Paper Findings
1. **Scoring Formula Leakage (`D7b`, `D4`, 6-Fold Cross-Tissue Audit):** The standard `1e-6` LFC Spearman metric leaks shared `control == 0` sparsity (`15.2%` in Hippocampus Mouse 2, `40.5%` 3-fold Hippo mean, `27.0%` 3-fold SPAC-seq mean), allowing a zero-biology `+0.001` constant dummy to beat every model in **both** tissues and accounting for >95% of Mode B's apparent multi-ring oracle gain (`1.003` -> `+0.0123 / +0.0044`).
2. **Weak Reproducible Tissue Signal (`D1`, `D4` Observed, Mouse-to-Mouse Ceiling):** Cross-half debiasing reduces apparent Hippocampus dimensionality from raw `PR = 14.32` down to `PR = 1.09` alongside near-zero Ring-1 VST split-half cosine (`+0.0021`), and direct mouse-to-mouse biological reproducibility across animals (`3` pairs/tissue) is near zero under zero-leak scoring (`+0.0064` Hippo `direct_additive` ρ; `+0.0116` SPAC); SPAC-seq near/far distance effects remain **non-estimable** (`0/9` folds with eligible near/far centers).
3. **Observational Models Capture Shared Tissue Patterns (`D2`, `D3`, `D5`, `D6`):** Across `n = 3` mice per tissue (6 folds total), independent observational architectures (`Cellina GAT`, `Cellina MLP`, `RefSpatialVAE`) resemble one another more closely than measured responses (`unmodified_lfc` `hard_zero` `cos = 0.531` vs `0.173` in Hippo; `0.482` vs `0.180` in SPAC), while direct-change alignment is weak in absolute terms (`cos = 0.071` vs `-0.007` Hippo; `0.179` vs `-0.013` SPAC) and accompanied by `22x–163x` amplitude collapse (`D2`). Because each tissue has 3 mice, these cross-tissue patterns provide supportive rather than large-scale replication evidence.
4. **Identifiability Mechanism & Simulator Positive Control (`D8`):** Latent niche confounding (`gamma = ||B||/||A|| = 2.50`) reproduces D1–D3 in a constant-variance 2D simulator; evaluated on independent held-out simulation seeds, perturbation-paired training (`SimGNN_interv`) avoids niche-driven dimensionality collapse (`PR = 13.7` vs `2.9`) and improves recovery at moderate confounding (`gamma = 2.50–4.00`) before weakening near the measurement-noise floor (`gamma >= 6.5`). Because this tests only the simulated system, whether intervention-trained models succeed in real tissue remains an open question.

## Day-2 Decision Point Check
- **D1 (Literal Half-A Noise Band)**: `KILLED_BY_LITERAL_HALF_A_NOISE_FLOOR`
- **D1 (Noise-Corrected Cross-Half Signal PR)**: `KILLED_EVEN_AGAINST_DEBIASED_SIGNAL_PR`
- **D7 (10,000-Permutation Null + 4-Way Rescoring)**: `MIDDLE_CASE`
- **Project-Kill Combination (`D1 killed AND D7 awkward`)**: literal=`False`, debiased=`False`

## Pre-Registered Status Board (D1–D8)

| ID | Status / Verdict | Key Finding |
|---|---|---|
| **D1** | `KILLED_BY_LITERAL_HALF_A_NOISE_FLOOR` | Half-A single-split PR is 14.53 (95% band [14.40, 14.65]) vs full-data Measured PR 14.32 and pure-noise (A-B)/2 PR 15.22. As predicted by sampling-noise inflation, Half-A PR is near 14-15 because halving N increases i.i.d. locus noise. Crucially, the noise-corrected cross-half signal PR is 1.09 (95% band [0.93, 1.24]). |
| **D2** | `CONFIRMED` | Across all 20 (detection x pseudocount) cells for all 3 core models, max median amplitude ratio is 0.0448 (<0.20) and min relative error is 0.9871 (>0.95). Pseudocount-free shifted_log1p VST max amplitude ratio is 0.0035. |
| **D3** | `CONFIRMED` | Model-model cosine [0.375, 0.589] vs model-data [0.145, 0.271]; independent pair (Cellina GAT vs RefSpatialVAE) 1st principal angle = 24.1 deg; top named axis for v1 is measured_truth_pc1 (|cos|=0.157). |
| **D4** | `CONFIRMED_ATTRIBUTED_SHARED_CONTROL_DENOMINATOR_LEAK` | Positive control PASSED (matched SNR secretome - intracellular = +0.287, Wilcoxon p=7.63e-06); 5/5 models have 95% CI containing 0 or favoring intracellular across 17 loci. |
| **D5** | `CONFIRMED` | Models strongly align with training-free smoothers (max cos hard_zero=0.610, oracle=0.942; S2 DE-weighted rho=0.508). |
| **D6** | `REPORTED_SUPPORTING_PANEL` | Parsed all 12 per-epoch training histories (all 4 architectures x 3 mice). Across n=12 retained checkpoints, val reconstruction sits tightly in [0.967, 0.992] while hard_zero cosine sits in [0.092, 0.271] (gap=0.818; Spearman rho=0.119, 95% CI [-0.676, 0.752]). |
| **D7** | `MIDDLE_CASE` | 3/3 core deep models clear the 95th permutation percentile (q99: 3/3); linear_cis_shift ranks across 4 metrics = {'m1_de_weighted': 1, 'm2_all_gene_spearman': 1, 'm3_half_a_panel': 1, 'm4_pearson_lfc': 1} (flips=False); empirical Half-A vs Half-B DE-weighted median rho = 0.789 (SB sqrt ceiling = 0.939 vs archived 0.615). CRITICAL DENOMINATOR-LEAK FINDING: 15.2% of (locus, gene) control entries are 0; a zero-biology constant +0.001 dummy scores DE-weighted rho=0.726 (OOM=0.312, all-gene=0.366), and under strictly zero-leak direct additive delta, Cellina GAT (p=0.222) and RefSpatialVAE (p=0.097) fail to beat permutation while all models collapse to PR=1.5-3.2. |
| **D8** | `CONFIRMED` | All three collapse signatures (D1 PR drop, D2 amplitude shrinkage, D3 MLP-GNN convergence above truth) emerge monotonically from a single latent-niche sweep; best match to real tissue at gamma=2.50. |

## D2 Scale-Aware Metrics Beside Spearman ρ (Mouse 2, `hard_zero`)

| Model | Amp Ratio | Fold Small | Rel Err | R² (%) | α* | Rescaled Rel Err | DE-wtd ρ (12) |
|---|---:|---:|---:|---:|---:|---:|---:|
| cellina_gat | 0.0240 | 41.7x | 0.994 | 1.11% | 7.8x | 0.974 | 0.484 |
| cellina_mlp | 0.0448 | 22.3x | 0.987 | 2.57% | 6.3x | 0.960 | 0.321 |
| linear_cis_shift | 0.2066 | 4.8x | 0.925 | 14.45% | 1.9x | 0.892 | 0.512 |
| refspatialvae | 0.0070 | 143.8x | 0.999 | 0.17% | 16.5x | 0.989 | 0.310 |
| spatialprop_raw | 0.0675 | 14.8x | 0.987 | 2.52% | 3.2x | 0.977 | 0.145 |
| spatialprop_tempered | 0.0062 | 162.5x | 0.999 | 0.12% | 6.7x | 0.998 | 0.186 |
| predicting_zero | 0.0000 | infx | 1.000 | 0.00% | 0.0x | 1.000 | 0.000 |
| global_mean | 0.0000 | infx | 1.000 | 0.00% | 0.0x | 1.000 | 0.000 |
| receiver_type_mean | 0.0000 | infx | 1.000 | 0.00% | 0.0x | 1.000 | 0.000 |
| systema_pan_centroid | 0.0000 | infx | 1.000 | 0.00% | 0.0x | 1.000 | 0.000 |
| linear_ncem | 0.0000 | infx | 1.000 | 0.00% | 0.0x | 1.000 | 0.000 |

## D7 10,000-Permutation Locus-Label Null (Mouse 2, 12 Primary Loci, DE-weighted ρ)

| Model | Arm | Observed ρ | Perm Mean | Perm 95th | Perm 99th | Emp p | Beats q95 |
|---|---|---:|---:|---:|---:|---:|:---:|
| cellina_gat | hard_zero | 0.484 | -0.077 | 0.052 | 0.110 | 0.0001 | True |
| cellina_gat | oracle_full | 0.610 | -0.124 | 0.034 | 0.106 | 0.0001 | True |
| cellina_mlp | hard_zero | 0.321 | -0.175 | -0.051 | 0.007 | 0.0001 | True |
| cellina_mlp | oracle_full | 0.534 | -0.156 | -0.002 | 0.071 | 0.0001 | True |
| concert | correct_guide | 0.331 | -0.001 | 0.169 | 0.244 | 0.0012 | True |
| linear_cis_shift | hard_zero | 0.512 | -0.194 | -0.038 | 0.032 | 0.0001 | True |
| refspatialvae | hard_zero | 0.310 | -0.121 | -0.012 | 0.035 | 0.0001 | True |
| refspatialvae | oracle_full | 0.585 | -0.167 | -0.003 | 0.073 | 0.0001 | True |
| spatialprop_raw | hard_zero | 0.145 | -0.001 | 0.078 | 0.107 | 0.0002 | True |
| spatialprop_raw | oracle_full | 0.433 | -0.116 | 0.005 | 0.061 | 0.0001 | True |
| spatialprop_tempered | hard_zero | 0.186 | -0.179 | -0.078 | -0.030 | 0.0001 | True |
| spatialprop_tempered | oracle_full | 0.461 | -0.122 | 0.008 | 0.070 | 0.0001 | True |

## D7 Four-Way Metric Rescoring (Mouse 2, `hard_zero`)

| Model | M1 DE-wtd ρ (rank) | M2 All-gene ρ (rank) | M3 Half-A panel (rank) | M4 Pearson LFC (rank) |
|---|---:|---:|---:|---:|
| cellina_gat | 0.484 (#2) | 0.136 (#3) | 0.456 (#3) | 0.237 (#3) |
| cellina_mlp | 0.321 (#3) | 0.182 (#2) | 0.458 (#2) | 0.285 (#2) |
| concert | 0.331 | -0.003 | 0.125 | 0.028 |
| linear_cis_shift | 0.512 (#1) | 0.257 (#1) | 0.531 (#1) | 0.430 (#1) |
| refspatialvae | 0.310 (#4) | 0.107 (#5) | 0.363 (#4) | 0.148 (#5) |
| spatialprop_raw | 0.145 (#6) | 0.117 (#4) | 0.331 (#5) | 0.210 (#4) |
| spatialprop_tempered | 0.186 (#5) | 0.079 (#6) | 0.292 (#6) | 0.104 (#6) |

## D7b Shared-Control Denominator-Leak Audit (`log2((max(ctrl + Δ, 0) + 1e-6)/(ctrl + 1e-6))`)

| Zero-Biology Dummy | Unmodified DE-wtd ρ (12) | Unmodified OOM DE ρ (12) | Unmodified All-gene ρ (17) | Unmodified Cosine | Direct-Additive Max Abs |
|---|---:|---:|---:|---:|---:|
| constant_plus_0.0001 | +0.7235 | +0.3134 | +0.3648 | +0.4986 | 2.92e-15 |
| constant_plus_0.001 | +0.7260 | +0.3123 | +0.3660 | +0.5044 | 1.54e-15 |
| constant_plus_0.01 | +0.7336 | +0.3195 | +0.3741 | +0.5089 | 2.89e-15 |
| constant_plus_0.1 | +0.7382 | +0.3372 | +0.3888 | +0.5105 | 1.11e-15 |
| random_gaussian_sigma_0p01_clipped | +0.1384 | +0.1506 | +0.1515 | +0.2288 | — |

## D7b Strictly Zero-Leak Direct Additive Delta (10,000-Perm Null, 25,556 Expressed)

| Model | Arm | Effective Dim PR | Cosine to Truth | Observed ρ | Perm 95th | Emp p | Beats q95 |
|---|---|---:|---:|---:|---:|---:|:---:|
| cellina_gat | hard_zero | 1.53 | -0.0162 | +0.0143 | +0.0177 | 0.2217 | False |
| cellina_gat | oracle_full | 3.63 | +0.0272 | +0.0229 | +0.0084 | 0.0001 | True |
| cellina_mlp | hard_zero | 2.82 | +0.0126 | +0.0130 | +0.0119 | 0.0299 | True |
| cellina_mlp | oracle_full | 2.81 | +0.0251 | +0.0280 | +0.0116 | 0.0001 | True |
| linear_cis_shift | hard_zero | 2.93 | +0.0066 | +0.0121 | +0.0089 | 0.0015 | True |
| refspatialvae | hard_zero | 3.21 | +0.0002 | +0.0106 | +0.0122 | 0.0974 | False |
| refspatialvae | oracle_full | 4.06 | +0.0313 | +0.0347 | +0.0054 | 0.0001 | True |
| spatialprop_raw | hard_zero | 3.99 | +0.0096 | +0.0114 | +0.0077 | 0.0014 | True |
| spatialprop_raw | oracle_full | 2.52 | +0.0193 | +0.0174 | +0.0052 | 0.0001 | True |
| spatialprop_tempered | hard_zero | 3.51 | +0.0028 | +0.0120 | +0.0001 | 0.0001 | True |
| spatialprop_tempered | oracle_full | 6.42 | +0.0100 | +0.0113 | +0.0044 | 0.0001 | True |

## D4 Multi-Ring Distance Decay (Ring 1: 1–15, Ring 2: 16–30, Ring 3: 31–45)

Median Ring 2/Ring 1 gain ratio: Mode A fixed-prediction scoring = 0.341; Mode B fresh strict-FP32 receiver-forward = 1.003. Under strictly zero-leak direct additive delta, Mode B gain collapses to R1 = +0.0123, R2 = +0.0044, R3 = +0.0066 (attribution: `SHARED_CONTROL_DENOMINATOR_LEAK`).

| Eval Mode | Model | Ring 1 Gain | Ring 2 Gain | Ring 3 Gain | R2/R1 Ratio | Leak-Free Add R1 | Leak-Free Add R2 | Leak-Free Add R3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| modeA_fixed_pred_vs_ring_truth | cellina_gat | 0.199 | 0.055 | 0.019 | 0.276 | +0.0100 | +0.0052 | -0.0084 |
| modeA_fixed_pred_vs_ring_truth | cellina_mlp | 0.171 | 0.039 | 0.024 | 0.230 | +0.0149 | +0.0081 | -0.0035 |
| modeA_fixed_pred_vs_ring_truth | refspatialvae | 0.289 | 0.099 | 0.127 | 0.341 | +0.0244 | +0.0163 | +0.0097 |
| modeA_fixed_pred_vs_ring_truth | spatialprop_raw | 0.344 | 0.185 | 0.030 | 0.538 | +0.0066 | -0.0020 | -0.0042 |
| modeA_fixed_pred_vs_ring_truth | spatialprop_tempered | 0.511 | 0.444 | 0.286 | 0.869 | -0.0012 | +0.0047 | +0.0124 |
| modeB_ring_receiver_forward_fp32 | cellina_gat | 0.201 | 0.148 | 0.128 | 0.737 | +0.0041 | -0.0053 | -0.0206 |
| modeB_ring_receiver_forward_fp32 | cellina_mlp | 0.167 | 0.167 | 0.201 | 1.003 | +0.0216 | +0.0138 | +0.0051 |
| modeB_ring_receiver_forward_fp32 | refspatialvae | 0.266 | 0.237 | 0.279 | 0.891 | +0.0391 | +0.0236 | +0.0167 |
| modeB_ring_receiver_forward_fp32 | spatialprop_raw | 0.411 | 0.415 | 0.382 | 1.011 | +0.0123 | +0.0029 | +0.0068 |
| modeB_ring_receiver_forward_fp32 | spatialprop_tempered | 0.529 | 0.760 | 0.663 | 1.435 | +0.0050 | +0.0044 | +0.0066 |

## Per-Mouse Zero-Control & SpatialProp Scale Reconciliation (Uniform Definition)

Using the exact `D7b` definition (`control_linear[targets][:, expressed] == 0.0`), the `15.2%` (`D7b`) and `40.5%` (3-fold Hippo) figures differ solely because Mouse 2 (`GSM9659883`, `15.24%`) is less sparse than `GSM8449354` (`49.27%`) and `GSM9659884` (`56.91%`). Likewise, `spatialprop_tempered` (`oracle_full`) exhibits extreme linear-scale overshoot (`max_abs_delta` up to `6,724`, `R² = -14,323%`) in the sparser mice, explaining its `3-fold mean R² = -6,561%` despite positive log-ratio Spearman (`+0.329`).

| Tissue | Mouse | Targets | Expressed Genes | Zero-Ctrl (Expr) | Zero-Ctrl (All) | SpatialProp Tempered Max |Δ| | SpatialProp Tempered R² |
|---|---|---:|---:|---:|---:|---:|---:|
| hippo | GSM8449354 | 17 | 27825 | 49.27% | 51.28% | 6,724.1 | -14,323.0% |
| hippo | GSM9659883 | 17 | 25556 | 15.24% | 23.55% | 67.3 | +3.3% |
| hippo | GSM9659884 | 17 | 27996 | 56.91% | 58.38% | 4,701.0 | -5,364.5% |
| spac | M001 | 41 | 2749 | 28.14% | 29.11% | — | — |
| spac | M002 | 41 | 2748 | 29.15% | 30.13% | — | — |
| spac | M003 | 41 | 2733 | 23.76% | 25.18% | — | — |

## Direct Mouse-to-Mouse Biological Reproducibility (Observed Responses Across Animals)

Pairwise agreement between measured held-out animal responses on shared target knockouts (`17` shared loci in Hippocampus across 3 mouse pairs; `41` shared loci in SPAC-seq across 3 mouse pairs) and shared expressed genes. Under zero-leak `direct_additive` and `shifted_log1p_vst` comparisons, cross-animal biological reproducibility is near zero in both tissues—establishing a tight empirical data ceiling on how much out-of-mouse prediction is recoverable.

| Tissue | Pair | Scoring Mode | Shared Loci | Shared Expr | All-Gene ρ | Top-200 |ΔA| ρ | Mean Cos | 1st Angle (°) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| hippo | GSM8449354–GSM9659883 | direct_additive | 17 | 25209 | +0.0033 | -0.0226 | +0.0442 | 36.42 |
| hippo | GSM8449354–GSM9659883 | shifted_log1p_vst | 17 | 25209 | -0.0004 | +0.0200 | +0.0030 | 86.03 |
| hippo | GSM8449354–GSM9659883 | unmodified_lfc | 17 | 25209 | -0.0237 | -0.0568 | -0.0132 | 81.09 |
| hippo | GSM8449354–GSM9659884 | direct_additive | 17 | 27649 | +0.0174 | +0.0020 | -0.0139 | 43.76 |
| hippo | GSM8449354–GSM9659884 | shifted_log1p_vst | 17 | 27649 | +0.0088 | +0.0108 | +0.0104 | 81.26 |
| hippo | GSM8449354–GSM9659884 | unmodified_lfc | 17 | 27649 | +0.0346 | -0.0036 | +0.0265 | 67.06 |
| hippo | GSM9659883–GSM9659884 | direct_additive | 17 | 25380 | -0.0014 | -0.0118 | +0.0274 | 26.03 |
| hippo | GSM9659883–GSM9659884 | shifted_log1p_vst | 17 | 25380 | -0.0028 | -0.0190 | +0.0013 | 86.91 |
| hippo | GSM9659883–GSM9659884 | unmodified_lfc | 17 | 25380 | -0.0158 | -0.0060 | -0.0109 | 81.97 |
| spac | M001–M002 | direct_additive | 41 | 2734 | +0.0145 | +0.0234 | -0.1054 | 3.56 |
| spac | M001–M002 | shifted_log1p_vst | 41 | 2734 | +0.0146 | +0.0226 | +0.0023 | 46.45 |
| spac | M001–M002 | unmodified_lfc | 41 | 2734 | +0.1010 | +0.0783 | +0.0037 | 43.95 |
| spac | M001–M003 | direct_additive | 41 | 2719 | +0.0194 | +0.0248 | -0.0736 | 3.52 |
| spac | M001–M003 | shifted_log1p_vst | 41 | 2719 | +0.0094 | +0.0170 | -0.0023 | 45.66 |
| spac | M001–M003 | unmodified_lfc | 41 | 2719 | +0.0867 | +0.0926 | +0.0080 | 50.15 |
| spac | M002–M003 | direct_additive | 41 | 2718 | +0.0008 | -0.0402 | +0.0667 | 4.22 |
| spac | M002–M003 | shifted_log1p_vst | 41 | 2718 | +0.0007 | -0.0113 | -0.0054 | 48.27 |
| spac | M002–M003 | unmodified_lfc | 41 | 2718 | +0.0598 | +0.0956 | -0.0077 | 47.82 |

| Tissue (3-Pair Mean) | Scoring Mode | All-Gene ρ | Top-200 |ΔA| ρ | Mean Cos | 1st Angle (°) |
|---|---|---:|---:|---:|---:|
| hippo | direct_additive | +0.0064 | -0.0108 | +0.0192 | 35.40 |
| hippo | shifted_log1p_vst | +0.0019 | +0.0039 | +0.0049 | 84.73 |
| hippo | unmodified_lfc | -0.0016 | -0.0221 | +0.0008 | 76.71 |
| spac | direct_additive | +0.0116 | +0.0027 | -0.0374 | 3.77 |
| spac | shifted_log1p_vst | +0.0082 | +0.0094 | -0.0018 | 46.79 |
| spac | unmodified_lfc | +0.0825 | +0.0889 | +0.0013 | 47.31 |

## 6-Fold Cross-Tissue D3 Convergence (Supportive Evidence, n=3 Mice/Tissue)

Because each tissue has only 3 mice and direct-change similarities are small in absolute terms, these 6-fold D3 metrics are supportive rather than a large-scale replication study.

| Tissue | Arm | Scoring Mode | Model–Model Cos | Model–Truth Cos | Gap | Mean 1st Angle (°) | GAT–VAE Cos | GAT–VAE Angle (°) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| hippo | hard_zero | direct_additive | +0.0706 | -0.0068 | +0.0774 | 1.44 | -0.0142 | 1.72 |
| hippo | hard_zero | unmodified_lfc | +0.5310 | +0.1732 | +0.3578 | 8.85 | +0.5111 | 8.05 |
| hippo | oracle_full | direct_additive | +0.1089 | +0.0107 | +0.0982 | 5.08 | +0.0914 | 6.10 |
| hippo | oracle_full | unmodified_lfc | +0.8270 | +0.4589 | +0.3682 | 15.02 | +0.8308 | 15.96 |
| spac | hard_zero | direct_additive | +0.1788 | -0.0132 | +0.1920 | 4.71 | +0.1603 | 5.83 |
| spac | hard_zero | unmodified_lfc | +0.4818 | +0.1798 | +0.3019 | 23.10 | +0.4636 | 24.98 |
| spac | oracle_full | direct_additive | +0.1184 | +0.1102 | +0.0082 | 2.72 | -0.0033 | 3.47 |
| spac | oracle_full | unmodified_lfc | +0.3182 | +0.2513 | +0.0669 | 25.57 | +0.2647 | 27.99 |

## Symmetric 6-Fold Cross-Tissue Leak-Free & Scale-Aware Audit (Hippocampus + SPAC-seq)

Mean zero-control entry fraction across expressed genes: Hippocampus 3-fold = 40.5%, SPAC-seq 3-fold = 27.0%. SPAC-seq near/far distance stratification: `non_estimable (0/9 folds with eligible near/far centers)`. Across BOTH tissues, a zero-biology constant `+0.001` dummy beats every evaluated model under unmodified `1e-6` LFC (and retains residual rank monotonicity under `shifted_log1p_vst` via `1/(ctrl+s)`), whereas strictly zero-leak `direct_additive` delta (`pred - ctrl`) eliminates the dummy (`Spearman = 0.000`, `cosine = 0.000`, `R² = 0.00%`, `PR = 0.00`).

| Tissue | Scoring Mode | Model | Arm | All-Gene ρ | Cosine | Amp Ratio | R² (%) | PR |
|---|---|---|---|---:|---:|---:|---:|---:|
| hippo | direct_additive | concert | correct_guide | +0.0022 | +0.0411 | 0.4247 | -38.76% | 1.82 |
| hippo | direct_additive | cellina_gat | hard_zero | +0.0231 | -0.0277 | 0.0009 | -0.00% | 1.64 |
| hippo | direct_additive | cellina_mlp | hard_zero | +0.0162 | -0.0096 | 0.0025 | +0.03% | 2.09 |
| hippo | direct_additive | refspatialvae | hard_zero | +0.0231 | +0.0169 | 0.0003 | +0.00% | 1.72 |
| hippo | direct_additive | spatialprop_raw | hard_zero | +0.0154 | +0.0116 | 0.0014 | +0.02% | 1.17 |
| hippo | direct_additive | spatialprop_tempered | hard_zero | +0.0264 | +0.1112 | 0.1316 | +0.68% | 1.11 |
| hippo | direct_additive | cellina_gat | oracle_full | +0.0318 | +0.0166 | 0.0671 | +0.13% | 2.21 |
| hippo | direct_additive | cellina_mlp | oracle_full | +0.0262 | -0.0545 | 0.1270 | -2.38% | 2.07 |
| hippo | direct_additive | refspatialvae | oracle_full | +0.0335 | +0.0700 | 0.0293 | +0.29% | 2.37 |
| hippo | direct_additive | spatialprop_raw | oracle_full | +0.0370 | +0.0111 | 0.0815 | -1.25% | 1.13 |
| hippo | direct_additive | spatialprop_tempered | oracle_full | +0.0227 | +0.0378 | 6.2943 | -6561.36% | 1.22 |
| hippo | direct_additive | dummy_const_plus_0.001 | zero_biology | +0.0000 | +0.0000 | 0.0000 | +0.00% | 0.00 |
| hippo | shifted_log1p_vst | concert | correct_guide | +0.0040 | +0.0042 | 0.0895 | -2.55% | 6.44 |
| hippo | shifted_log1p_vst | cellina_gat | hard_zero | +0.0255 | +0.0148 | 0.0003 | +0.00% | 2.00 |
| hippo | shifted_log1p_vst | cellina_mlp | hard_zero | +0.0228 | +0.0206 | 0.0005 | +0.00% | 3.02 |
| hippo | shifted_log1p_vst | refspatialvae | hard_zero | +0.0228 | +0.0206 | 0.0001 | +0.00% | 3.18 |
| hippo | shifted_log1p_vst | spatialprop_raw | hard_zero | +0.0155 | +0.0079 | 0.0001 | +0.00% | 3.69 |
| hippo | shifted_log1p_vst | spatialprop_tempered | hard_zero | +0.0087 | +0.0092 | 0.0043 | +0.00% | 3.79 |
| hippo | shifted_log1p_vst | cellina_gat | oracle_full | +0.0711 | +0.0605 | 0.0195 | +0.15% | 4.85 |
| hippo | shifted_log1p_vst | cellina_mlp | oracle_full | +0.0808 | +0.0601 | 0.0328 | +0.21% | 5.23 |
| hippo | shifted_log1p_vst | refspatialvae | oracle_full | +0.0801 | +0.0613 | 0.0107 | +0.15% | 5.39 |
| hippo | shifted_log1p_vst | spatialprop_raw | oracle_full | +0.0442 | +0.0318 | 0.0050 | +0.01% | 3.35 |
| hippo | shifted_log1p_vst | spatialprop_tempered | oracle_full | +0.0787 | +0.0490 | 0.0168 | +0.12% | 4.68 |
| hippo | shifted_log1p_vst | dummy_const_plus_0.001 | zero_biology | +0.4071 | +0.3929 | 0.0018 | +0.14% | 11.02 |
| hippo | unmodified_lfc | concert | correct_guide | +0.0090 | +0.0398 | 0.0199 | +0.13% | 9.07 |
| hippo | unmodified_lfc | cellina_gat | hard_zero | +0.0903 | +0.1652 | 0.0515 | +1.62% | 2.75 |
| hippo | unmodified_lfc | cellina_mlp | hard_zero | +0.1429 | +0.1984 | 0.0721 | +3.04% | 7.28 |
| hippo | unmodified_lfc | refspatialvae | hard_zero | +0.1272 | +0.1561 | 0.0416 | +1.53% | 4.03 |
| hippo | unmodified_lfc | spatialprop_raw | hard_zero | +0.1337 | +0.1382 | 0.0633 | +1.74% | 6.60 |
| hippo | unmodified_lfc | spatialprop_tempered | hard_zero | +0.1083 | +0.1196 | 0.0532 | +0.83% | 2.71 |
| hippo | unmodified_lfc | cellina_gat | oracle_full | +0.3663 | +0.4504 | 0.3320 | +19.36% | 10.24 |
| hippo | unmodified_lfc | cellina_mlp | oracle_full | +0.3617 | +0.4701 | 0.3743 | +21.94% | 10.77 |
| hippo | unmodified_lfc | refspatialvae | oracle_full | +0.3547 | +0.4561 | 0.2934 | +18.07% | 10.97 |
| hippo | unmodified_lfc | spatialprop_raw | oracle_full | +0.3004 | +0.3977 | 0.3502 | +16.36% | 12.26 |
| hippo | unmodified_lfc | spatialprop_tempered | oracle_full | +0.3289 | +0.4289 | 0.4362 | +18.76% | 11.97 |
| hippo | unmodified_lfc | dummy_const_plus_0.001 | zero_biology | +0.4438 | +0.5401 | 0.4349 | +29.51% | 10.83 |
| spac | direct_additive | concert | correct_guide | +0.0284 | +0.0758 | 0.2813 | -5.36% | 8.27 |
| spac | direct_additive | cellina_gat | hard_zero | +0.0228 | +0.0211 | 0.0000 | +0.00% | 2.08 |
| spac | direct_additive | cellina_mlp | hard_zero | -0.0004 | -0.0472 | 0.0010 | -0.01% | 2.62 |
| spac | direct_additive | linear_cis_shift | hard_zero | -0.0076 | -0.1751 | 0.1637 | -13.87% | 1.01 |
| spac | direct_additive | refspatialvae | hard_zero | +0.0083 | -0.0135 | 0.0001 | -0.00% | 1.20 |
| spac | direct_additive | cellina_gat | oracle_full | +0.0324 | +0.0955 | 0.0087 | +0.17% | 1.31 |
| spac | direct_additive | cellina_mlp | oracle_full | +0.0651 | +0.1625 | 0.0811 | +2.57% | 2.44 |
| spac | direct_additive | refspatialvae | oracle_full | +0.0466 | +0.0726 | 0.0080 | +0.05% | 1.88 |
| spac | direct_additive | dummy_const_plus_0.001 | zero_biology | +0.0000 | +0.0000 | 0.0000 | +0.00% | 0.00 |
| spac | shifted_log1p_vst | concert | correct_guide | +0.0227 | +0.0067 | 0.2843 | -7.59% | 32.38 |
| spac | shifted_log1p_vst | cellina_gat | hard_zero | +0.0217 | +0.0155 | 0.0000 | +0.00% | 2.28 |
| spac | shifted_log1p_vst | cellina_mlp | hard_zero | +0.0118 | +0.0040 | 0.0007 | +0.00% | 3.72 |
| spac | shifted_log1p_vst | linear_cis_shift | hard_zero | -0.0021 | -0.0084 | 0.0241 | -0.13% | 1.42 |
| spac | shifted_log1p_vst | refspatialvae | hard_zero | +0.0127 | +0.0055 | 0.0001 | +0.00% | 1.55 |
| spac | shifted_log1p_vst | cellina_gat | oracle_full | +0.0303 | +0.0241 | 0.0076 | +0.01% | 2.73 |
| spac | shifted_log1p_vst | cellina_mlp | oracle_full | +0.0743 | +0.0686 | 0.0611 | +0.33% | 3.34 |
| spac | shifted_log1p_vst | refspatialvae | oracle_full | +0.0478 | +0.0415 | 0.0074 | +0.04% | 1.85 |
| spac | shifted_log1p_vst | dummy_const_plus_0.001 | zero_biology | +0.4590 | +0.4784 | 0.0004 | +0.04% | 21.99 |
| spac | unmodified_lfc | concert | correct_guide | +0.0755 | +0.1811 | 0.3655 | -0.06% | 26.26 |
| spac | unmodified_lfc | cellina_gat | hard_zero | +0.0670 | +0.1675 | 0.0460 | +1.45% | 7.03 |
| spac | unmodified_lfc | cellina_mlp | hard_zero | +0.0967 | +0.1993 | 0.1472 | +4.49% | 9.37 |
| spac | unmodified_lfc | linear_cis_shift | hard_zero | +0.1107 | +0.1968 | 0.3306 | +4.55% | 10.61 |
| spac | unmodified_lfc | refspatialvae | hard_zero | +0.0871 | +0.1726 | 0.0641 | +1.97% | 6.08 |
| spac | unmodified_lfc | cellina_gat | oracle_full | +0.1281 | +0.2420 | 0.2448 | +5.22% | 13.30 |
| spac | unmodified_lfc | cellina_mlp | oracle_full | +0.1305 | +0.2588 | 0.3767 | +5.76% | 13.06 |
| spac | unmodified_lfc | refspatialvae | oracle_full | +0.1267 | +0.2531 | 0.2521 | +5.82% | 8.40 |
| spac | unmodified_lfc | dummy_const_plus_0.001 | zero_biology | +0.2297 | +0.5324 | 0.3614 | +25.45% | 22.38 |

## D8 Held-Out Simulator Positive Control (Perturbation-Paired `SimGNN_interv` vs `SimGNN_obs`)

Evaluated on independent held-out simulation seeds (`eval_seed = seed + 50000`, 3 seeds/γ). This demonstrates within the simulated system that training directly on perturbation-paired center→neighbor deltas avoids niche-driven dimensionality collapse (`PR = 13.7` vs `2.9` at `γ = 2.50`) and recovers higher directional fidelity (`cos = 0.420` vs `0.163`, `>3.8x` at `γ = 4.00`), while still hitting a measurement-noise SNR limit at `γ >= 6.5`; real-tissue efficacy remains an open question.

| γ | Model (`hard_zero`) | Truth PR | Pred PR | Amp Ratio | R² (%) | Cos to Truth | DE Spearman |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.05 | SimGNN_interv | 11.93 | 12.09 | 1.003 | +68.2% | +0.842 | +0.943 |
| 0.05 | SimGNN_obs | 11.93 | 12.22 | 0.571 | +72.8% | +0.922 | +0.963 |
| 0.15 | SimGNN_interv | 11.94 | 12.10 | 1.004 | +67.6% | +0.839 | +0.942 |
| 0.15 | SimGNN_obs | 11.94 | 12.14 | 0.558 | +71.5% | +0.921 | +0.963 |
| 0.35 | SimGNN_interv | 11.97 | 12.17 | 1.007 | +64.9% | +0.826 | +0.938 |
| 0.35 | SimGNN_obs | 11.97 | 11.78 | 0.537 | +69.6% | +0.914 | +0.962 |
| 0.75 | SimGNN_interv | 12.12 | 12.41 | 1.006 | +54.9% | +0.771 | +0.922 |
| 0.75 | SimGNN_obs | 12.12 | 9.51 | 0.425 | +55.6% | +0.865 | +0.941 |
| 1.50 | SimGNN_interv | 12.60 | 13.12 | 1.045 | +20.3% | +0.616 | +0.850 |
| 1.50 | SimGNN_obs | 12.60 | 5.07 | 0.197 | +18.6% | +0.559 | +0.783 |
| 2.50 | SimGNN_interv | 13.33 | 13.69 | 1.149 | -35.1% | +0.420 | +0.706 |
| 2.50 | SimGNN_obs | 13.33 | 2.91 | 0.102 | +2.3% | +0.163 | +0.341 |
| 4.00 | SimGNN_interv | 14.09 | 13.94 | 1.285 | -101.0% | +0.234 | +0.442 |
| 4.00 | SimGNN_obs | 14.09 | 2.64 | 0.105 | +0.0% | +0.061 | +0.131 |
| 6.50 | SimGNN_interv | 14.55 | 13.99 | 1.389 | -163.5% | +0.098 | +0.191 |
| 6.50 | SimGNN_obs | 14.55 | 2.51 | 0.120 | -0.9% | +0.024 | +0.050 |
| 10.00 | SimGNN_interv | 14.69 | 13.98 | 1.446 | -198.1% | +0.033 | +0.071 |
| 10.00 | SimGNN_obs | 14.69 | 2.42 | 0.125 | -1.1% | +0.012 | +0.012 |

## Benchmark Hygiene Checklist & Future Directions

### 1. Zero-Leak Evaluation Contract for Spatial Perturbation Benchmarks
- **Score strictly additive deltas (`pred_lin - ctrl_lin`) alongside scale-aware $R^2$ and amplitude ratio**: Both `log2((x + 1e-6)/(ctrl + 1e-6))` and `shifted_log1p` share the observed control vector in their denominator (`1/(ctrl + s)`), allowing a zero-biology constant shift (`+0.001`) to achieve high rank correlation across both Hippocampus (`+0.444` all-gene ρ, `29.5%` R²) and SPAC-seq (`+0.230` all-gene ρ, `25.5%` R²). Always report a constant-shift dummy control and verify it scores zero under the primary metric.
- **Always pair rank metrics with scale-aware metrics (`D2`) and debiased dimensionality (`D1`)**: Rank correlation hides 22x–163x amplitude collapse (`R² <= 2.6%`) and raw participation ratios (`14.3`) inflate sampling noise over a `1.09`-dimensional reproducible signal.
- **Include training-free spatial smoothers (`D5`) and multi-ring distance decay (`D4`)**: Any model claiming to learn paracrine signaling should outperform training-free neighbor smoothers (`S1`/`S2`) and show positive, distance-decaying Ring 1 → Ring 2 → Ring 3 gain under zero-leak scoring.
- **Report non-estimable slices explicitly**: In SPAC-seq, near/far distance stratification had 0 eligible centers across all 9 folds and must be reported as non-estimable rather than evidence of no distance effect.

### 2. Modeling & Experimental Directions to Break the D8 Identifiability Barrier
- **Interventional, perturbation-explicit training**: Because observational reconstruction cannot separate shared niche co-expression ($B$) from causal paracrine edges ($A$) once $\gamma = \|B\|/\|A\| > 1$ (`D6`, `D8`), future architectures should train directly on perturbation-paired deltas ($\Delta x_{\text{center}} \to \Delta x_{\text{neighbor}}$) or use guide identity as an instrumental variable combining perturbation conditioning with spatial message passing.
- **Higher-SNR secreted-ligand benchmarks**: Because untargeted genome-wide knockouts exhibit very weak reproducible trans-cellular SNR (`D1` cross-half PR `1.09`, `D4` Ring-1 VST split-half cosine `+0.0021`), next-generation benchmarks should prioritize known secreted-ligand / cytokine knockouts with higher replicate cell counts or curated ligand-receptor panels where $1/\gamma$ is identifiable.

## Figures Generated

- `outputs/limits_study/d1_d8/figures/fig2_d1_d2_direction_and_amplitude.png`
- `outputs/limits_study/d1_d8/figures/fig2_d1_d2_direction_and_amplitude.pdf`
- `outputs/limits_study/d1_d8/figures/fig3_d3_d7_shared_bias_and_null.png`
- `outputs/limits_study/d1_d8/figures/fig3_d3_d7_shared_bias_and_null.pdf`
- `outputs/limits_study/d1_d8/figures/fig4_d8_d4_mechanism_and_identifiability.png`
- `outputs/limits_study/d1_d8/figures/fig4_d8_d4_mechanism_and_identifiability.pdf`
- `outputs/limits_study/d1_d8/figures/figS_d5_d6_controls.png`
- `outputs/limits_study/d1_d8/figures/figS_d5_d6_controls.pdf`
