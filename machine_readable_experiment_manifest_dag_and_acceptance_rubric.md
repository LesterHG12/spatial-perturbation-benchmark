# Machine-Readable Experiment Manifest & Acceptance Rubric

## 1. YAML Configuration Manifest (`configs/experiment_manifest.yaml`)

GPT 6.1 Sol should parse the following YAML specification to configure paths, hyperparameters, ablation stages, and automated Go/No-Go assertions across `T00`–`T13`.

```yaml
experiment:
  name: "audit_diagnose_fix_spatial_perturb"
  target_venue: "ICML"
  random_seed: 42
  precision: "float32"

datasets:
  primary_hippocampus:
    path: "data/raw/hippo_stereoseq.h5ad"
    curated_path: "data/processed/hippo_curated.h5ad"
    expected_cells: 229775
    expected_loci: 18
    safe_harbour_label: "NTC_safe_harbour"
    unassigned_label: "Unassigned"
    hvg_count: 2000
    spatial_graphs:
      primary_knn: 15
      contact_radius_um: 15.0
      paracrine_min_um: 15.0
      paracrine_max_um: 80.0
    tropism_matching:
      annulus_min_um: 100.0
      annulus_max_um: 250.0
      fallback_max_um: 250.0
      trans_clean_niche_exclusion_um: 30.0
      observational_split_exclusion_um: 80.0
      matches_per_cell: 10
      min_clean_ring_neighbors: 5
  secondary_spacseq:
    path: "data/raw/spac_seq.h5ad"
    curated_path: "data/processed/spac_curated.h5ad"
    primary_knn: 15

ceiling_and_metrics:
  bootstrap_splits: 50
  high_reproducibility_rho_full_threshold: 0.25
  high_reproducibility_rho_split_exclusive_floor: 0.08
  receiver_pools: ["All", "Neuronal", "Glial"]
  gate_rule: "same animal-disjoint pool rho_full>=0.25 AND rho_split>0.08; any pool qualifies"
  min_high_repro_loci_go_gate: 3
  eval_gene_sets:
    - "top_200_niche_degs"
    - "top_2000_hvgs"
  apply_systema_centering: true
  apply_ntc_subtraction: true
  spearman_brown_correction: true

models:
  cellina:
    repo: "PMBio/cellina"
    z_dim: 32
    s_dim: 16
    macro_basis_dim: 32
    adv_weight: 1.0
    orth_weight_grid: [0.1, 1.0, 5.0]
    lr: 1.0e-3
    epochs: 100
    batch_size: 1024
  spatialprop:
    repo: "abuendia/spatial-prop"
    hidden_dim: 128
    num_layers: 2
    lr: 1.0e-3
    epochs: 100
  ref_spatial_vae:
    z_dim: 32
    s_dim: 16
    macro_basis_dim: 32
    orth_weight: 1.0
    contrastive_weight: 0.5
    twin_annulus_um: 150.0
    lr: 1.0e-3
    epochs: 100
    batch_size: 1024

fixes:
  fix1_tcis:
    intervention_kappa_sigma: 3.0
    use_denoised_layer: true
    use_collectri_directed_mask: true
    graphical_lasso_alphas: 10
  fix2_basal_deconfound:
    laplacian_eigenvectors: 16
    laplacian_bandwidth_um: 100.0
    composition_smoothing_um: 150.0
    freeze_macro_basis: true
  fix3_lr_bottleneck:
    receptor_gate_temperature: 0.25
    init_juxtacrine_lengthscale_um: 15.0
    init_secreted_lengthscale_um: 50.0
    learnable_lengthscale: true

ablation_ladder:
  - stage: "0_vanilla"
    fixes: []
  - stage: "1_plus_tcis"
    fixes: ["fix1_tcis"]
  - stage: "2_plus_deconfound"
    fixes: ["fix1_tcis", "fix2_basal_deconfound"]
  - stage: "3_full_causal_wrapper"
    fixes: ["fix1_tcis", "fix2_basal_deconfound", "fix3_lr_bottleneck"]
  - stage: "4_oracle_cis_upper_bound"
    fixes: ["oracle_cis", "fix2_basal_deconfound", "fix3_lr_bottleneck"]
```

---

## 2. Task Execution Dependency Graph (DAG)

```text
[T00: Data & Repo Audit]
         │
         ▼
[T01: Graphs, Macro-Basis & Holdout Splits] ──────────────┐
         │                                                │
         ▼                                                ▼
[T02: Ring-Purified & Tropism-Matched GT]     [T05: Train Observational Models]
         │                                                │
         ▼                                                │
[T03: Split-Half Ceiling & Go/No-Go Gate] ◄───────────────┤
         │                                                │
         ├──────────────────────┐                         │
         ▼                      ▼                         ▼
[T04: Trivial/Linear]   [T06: Zero-Shot Benchmark] ◄──────┘
                                │
         ┌──────────────────────┼──────────────────────┐
         ▼                      ▼                      ▼
[T07: Diag A Oracle-Cis] [T08: Diag B Spectral] [T09: Diag C Jacobian]
         │                      │                      │
         ▼                      │                      │
[T10: Fix 1 T_cis] ─────────────┤                      │
                                ▼                      │
                       [T11: Fix 2 Deconfound] ────────┤
                                                       ▼
                                              [T12: Fix 3 LR Bottleneck]
                                                       │
                                                       ▼
                                              [T13: I(g) & SPAC-seq Rep]
```

---

## 3. Paper Artifact Mapping & Failure-Recovery Playbook

| ICML Paper Element | Source Script & Output File | Required Quantitative Verification |
| :--- | :--- | :--- |
| **Figure 1 (Audit):** Split-half ceiling across $17$ loci + Vanilla Zero-Shot Ceiling Gap ($\eta$) | `t03_split_half_ceiling.py` & `t06_zeroshot_benchmark.py` $\rightarrow$ `results/zeroshot_benchmark.parquet` | Show Vanilla `Cellina` / `SpatialProp` achieve $\eta < 0.25$ on `High-Reproducibility` loci after *Systema* centering. |
| **Figure 2 (Diagnose):** (A) Oracle-Cis vs. Naive-KO jump; (B) Low-frequency spatial spectral energy $\rho_{\text{macro}}$; (C) Cross-cell Jacobian SAR & *Sparc/Lrp1/Eph* AUROC | `t07`, `t08`, `t09` $\rightarrow$ `diagnostics/*.parquet` | Confirm statistically significant Wilcoxon/paired-$t$ shifts ($p < 0.01$) across all three failure modes. |
| **Figure 3 (Fix):** Step-by-step Ablation Ladder ($\text{Vanilla} \rightarrow +\mathcal{T}_{\text{cis}} \rightarrow +\text{Deconfound} \rightarrow +\text{LR Mask} \cdots \text{Oracle-Cis}$) | `t10`, `t11`, `t12` $\rightarrow$ `results/ablation_ladder_summary.parquet` | Verify monotonic improvement in $\eta$ on `High-Reproducibility` loci, recovering $>50\%$ of the Oracle-Cis gap. |
| **Figure 4 (Theory & Generalization):** (A) *A priori* Identifiability Score $I(g)$ vs. $\eta_g$; (B) Cross-tissue replication on SPAC-seq | `t13_identifiability_and_spacseq.py` $\rightarrow$ `results/spac_seq_replication.parquet` | Confirm Spearman $\rho(I(g), \eta_g) > 0.65$ and consistent ablation ladder ordering on SPAC-seq. |

### Automated Failure-Recovery Rules for GPT 6.1 Sol
1. **If `T03` Go/No-Go Gate finds $< 3$ loci with $r_{1,2} \ge 0.25$ on `knn_15`:** Automatically evaluate `adj_contact_15um` and `adj_paracrine_80um` graphs from `T01` and apply the Negative Binomial Mixed-Effects shrinkage estimator (`T02` extension) to reduce single-section variance before re-running `T03`.
2. **If `T10` `T_cis-Obs` yields weak downstream ligand shifts ($< 10\%$ of Oracle-Cis recovery) due to high Stereo-seq sparsity:** Automatically promote `T_cis-scPrior` (dissociated Perturb-seq/foundation prior) as the primary Fix 1 variant while keeping `T_cis-Obs` in the ablation table to document the fundamental observational identifiability limit of single-cell *cis* cascades.
3. **If `SpatialProp` internal GNN layers resist RFF decoder concatenation in `T11`:** Apply Fix 2 to `SpatialProp` via **residualized target projection** (training `SpatialProp` on macro-basis-residualized expression $\mathbf{y}_v^{\text{res}} = \mathbf{y}_v - \hat{f}_{\text{macro}}(b(s_v))$) so all three fixes remain 100% compatible with external black-box spatial models.
