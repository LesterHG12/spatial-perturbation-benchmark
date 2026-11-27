# GPT 6.1 Sol: Autonomous Execution Protocol & Deterministic Task Prompts

## 1. Operational Guardrails for GPT 6.1 Sol

When executing this experimental pipeline, **GPT 6.1 Sol** must adhere strictly to the following engineering invariants:

1. **Zero Data Leakage Invariant:** Observational models (`Cellina`, `SpatialProp`, `RefSpatialVAE`, `NCEM-Linear`, and $\mathcal{T}_{\text{cis}}$) must **never** see cells from CRISPR-edited tissue sections—or, if within-section controls are used, must hold out entire tissue sections/animals (`mouse_id` / `section_id` split) during training.
2. **Deterministic Reproducibility:** Set `PYTHONHASHSEED=42`, `numpy.random.seed(42)`, and `torch.manual_seed(42)` (plus `torch.backends.cudnn.deterministic = True`) at the top of every script. Log git commit hash, package versions, and runtime hardware to `logs/run_metadata.json`.
3. **Fail-Fast Validation Gates:** Every task (`T00`–`T13`) ends with an explicit `assert` verification block. Do **not** proceed to downstream tasks if an upstream assertion fails; instead, diagnose and patch the upstream step first.
4. **Compute Routing:** Execute Tasks `T00`–`T04` on CPU (high-RAM worker, $\ge 64\;\text{GB}$). Execute Tasks `T05`–`T13` on GPU (CUDA, $\ge 24\;\text{GB}$ VRAM, mixed-precision `fp32` for Jacobian attribution).

---

## 2. Canonical Directory & `.h5ad` Schema Contract

All scripts must read and write using this exact directory tree and `AnnData` key schema:

```text
project_root/
├── configs/
│   └── experiment_manifest.yaml
├── data/
│   ├── raw/
│   │   ├── hippo_stereoseq.h5ad          # 229,775 cells, 18 loci
│   │   └── spac_seq.h5ad                 # Secondary validation cohort
│   └── processed/
│       ├── hippo_curated.h5ad            # Output of T01
│       ├── ground_truth_trans.parquet    # Output of T02
│       └── ceiling_metrics.parquet       # Output of T03
├── checkpoints/
│   ├── baselines/
│   ├── cellina_vanilla/
│   ├── spatialprop_vanilla/
│   ├── ref_vae_vanilla/
│   └── ablation_ladder/
├── diagnostics/
│   ├── oracle_cis_results.parquet        # Output of T07
│   ├── spectral_collapse.parquet         # Output of T08
│   └── jacobian_attribution.parquet      # Output of T09
├── results/
│   ├── ablation_ladder_summary.parquet   # Output of T10–T12
│   ├── identifiability_scores.parquet    # Output of T13
│   └── spac_seq_replication.parquet      # Output of T13
└── src/
    └── ... (modular Python scripts t00_*.py through t13_*.py)
```

### Mandatory `AnnData` (`hippo_curated.h5ad`) Key Schema
* `adata.X`: Library-size normalized ($\text{target\_sum}=10^4$), $\log(1+x)$ transformed expression matrix (`float32`).
* `adata.layers["counts"]`: Raw integer UMI counts (`int32`).
* `adata.layers["denoised"]`: kNN/scVI-denoised expression matrix (`float32`, fit strictly on training/control splits).
* `adata.obsm["spatial"]`: Physical tissue coordinates `(x_um, y_um)` in micrometers (`float32`, shape `(N, 2)`).
* `adata.obsm["macro_basis"]`: Coordinate-invariant macro-anatomical basis $b(s_v) \in \mathbb{R}^{32}$ (top $16$ normalized spatial graph Laplacian eigenvectors + smoothed $150\;\mu\text{m}$ subtype composition).
* `adata.obs["mouse_id"]`: Categorical animal identifier ($4$ mice).
* `adata.obs["section_id"]`: Categorical tissue section identifier.
* `adata.obs["cell_type"]`: Curated hippocampal cell subtype label (e.g., `CA1_Pyr`, `CA3_Pyr`, `DG_Granule`, `Astrocyte`, `Microglia`, `Oligo`, `OPC`, `Interneuron`, `Endothelial`).
* `adata.obs["anatomical_zone"]`: Macro-anatomical region (`CA1`, `CA3`, `DG`, `Subiculum`, `Cortex_Adj`).
* `adata.obs["guide_target"]`: String target gene symbol (`"Lrrk2"`, `"Srf"`, ..., `"NTC_safe_harbour"`, or `"Unassigned"`).
* `adata.obs["is_edited"]`: Boolean (`True` if `guide_target != "Unassigned"`).
* `adata.obs["split"]`: Deterministic split tag (`"train_ctrl"`, `"val_ctrl"`, `"test_perturbed"`).
* `adata.obsp["knn_15"]`: Symmetric binary/distance $15$-NN spatial adjacency matrix (BANKSY definition).
* `adata.obsp["adj_contact_15um"]`: Direct-contact adjacency ($d_{uv} \le 15\;\mu\text{m}$).
* `adata.obsp["adj_paracrine_80um"]`: Paracrine diffusion adjacency ($15\;\mu\text{m} < d_{uv} \le 80\;\mu\text{m}$).

---

## 3. Step-by-Step Task Specifications & Agent Prompts

### Phase 0: Environment & Codebase Verification

#### Task `T00`: Environment Setup, Repository Cloning & Prior-Art Check
* **Compute:** CPU | **Depends on:** None
* **Objective:** Verify dataset integrity, clone `PMBio/cellina`, `abuendia/spatial-prop`, and `mims-harvard/CONCERT`, extract LIANA consensus ligand-receptor pairs and CollecTRI TF-target regulons, and inspect `SpatialProp` / `CausalInteractionBench` APIs to prevent methodological overlap.
* **Mandatory Assertions:**
  * `assert hippo_stereoseq.shape[0] == 229775`
  * `assert len(unique_guides) == 18` ($17$ targeting + $1$ safe-harbour)
  * `assert "Sparc" in lr_pairs["ligand"].values and "Lrp1" in lr_pairs["receptor"].values`
* **Prompt for GPT 6.1 Sol:**
```text
Execute Task T00 (Environment & Prior-Art Verification).
1. Inspect `data/raw/hippo_stereoseq.h5ad` and verify cell count (229,775), gene count, spatial coordinate units (micrometers), mouse/section IDs, and guide assignment columns. Write a summary JSON to `logs/t00_data_audit.json`.
2. Verify imports and CLI/API entrypoints for `cellina` (PMBio/cellina), `spatial-prop` (abuendia/spatial-prop), `liana`, `scanpy`, and `torch_geometric`.
3. Export the mouse consensus Ligand-Receptor resource from `liana` (filtering for secreted ligands and plasma-membrane receptors, explicitly verifying Sparc, Lrp1, and Efna/Epha families) to `data/processed/mouse_lr_consensus.parquet`.
4. Export directed TF-target interactions from CollecTRI/DoRothEA to `data/processed/mouse_tf_regulons.parquet`.
5. Run assertions confirming all files exist, contain non-empty records, and match expected row/column counts.
```

---

### Phase 1: Ground-Truth Construction & Reproducibility Ceiling (Days 1–3, CPU)

#### Task `T01`: Spatial Graph Construction, Macro-Basis & Holdout Split
* **Compute:** CPU | **Depends on:** `T00`
* **Objective:** Standardize `hippo_curated.h5ad`, construct the $15$-NN BANKSY graph plus distance-stratified graphs ($\le 15\;\mu\text{m}$ and $15\text{--}80\;\mu\text{m}$), compute coordinate-invariant macro-anatomical basis $b(s_v)$, and define animal/section-level train/val/test splits.
* **Edge-Case Handling:** Ensure `train_ctrl` and `val_ctrl` splits never share a `section_id` with evaluation folds, and fit `denoised` layer strictly on `train_ctrl` before transforming `val_ctrl` and `test_perturbed`.
* **Mandatory Assertions:**
  * `assert adata.obsp["knn_15"].nnz == 229775 * 15` (directed)
  * `assert len(set(adata.obs.loc[adata.obs["split"]=="train_ctrl", "section_id"]) & set(adata.obs.loc[adata.obs["split"]=="val_ctrl", "section_id"])) == 0`
  * `assert not np.isnan(adata.obsm["macro_basis"]).any()`
* **Prompt for GPT 6.1 Sol:**
```text
Execute Task T01 (`src/t01_curate_graphs.py`).
1. Load `data/raw/hippo_stereoseq.h5ad`, store raw counts in `layers["counts"]`, normalize `X` to 1e4 counts per cell + `log1p`.
2. Build three sparse adjacency matrices in `obsp`:
   - `knn_15`: 15-nearest neighbors on `obsm["spatial"]` (excluding self-loops).
   - `adj_contact_15um`: Euclidean distance <= 15 um (excluding self-loops).
   - `adj_paracrine_80um`: 15 um < Euclidean distance <= 80 um.
3. Compute `obsm["macro_basis"]` (shape N x 32) per section by concatenating: (a) the first 16 non-trivial eigenvectors of the normalized spatial graph Laplacian (Gaussian kernel bandwidth = 100 um) and (b) locally smoothed cell-type proportions within a 150 um radius.
4. Assign animal/section-stratified splits in `obs["split"]` (`train_ctrl`, `val_ctrl`, `test_perturbed`) ensuring zero section overlap between `train_ctrl` and `val_ctrl`.
5. Compute kNN-denoised expression `layers["denoised"]` fit strictly on `train_ctrl` cells and projected to all cells. Save to `data/processed/hippo_curated.h5ad` and verify all assertions.
```

#### Task `T02`: Tropism-Matched & Ring-Purified Non-Cell-Autonomous Ground Truth
* **Compute:** CPU | **Depends on:** `T01`
* **Objective:** Estimate clean *cis* (cell-autonomous) and *trans* (non-cell-autonomous) ground-truth perturbation vectors for all $17$ targeting loci + safe-harbour NTC.
* **Algorithmic Spec:**
  1. For each guide-positive cell $u$, purify its receiver neighborhood $\mathcal{N}_{\text{clean}}(u) = \{v \in \mathcal{N}_{15}(u) : \text{guide}(v) = \text{Unassigned}\}$. Drop edited cells with $|\mathcal{N}_{\text{clean}}(u)| < 5$.
  2. Match each edited cell $u$ to $M = 10$ unedited control cells $\{u'_m\}$ on the **same section**, of the **exact same `cell_type`**, located within the $100\text{--}250\;\mu\text{m}$ annulus around $u$, whose $15$-NN rings contain zero guide-positive cells.
  3. Compute cell-level *trans* shift $\Delta \mathbf{y}_{\mathcal{N}(u)}$ (difference between mean expression in $\mathcal{N}_{\text{clean}}(u)$ and mean expression across the $10$ matched control rings) and *cis* shift $\Delta \mathbf{x}_u = \mathbf{x}_u - \frac{1}{10}\sum_m \mathbf{x}_{u'_m}$.
  4. Also compute multi-guide exposure-deconvolved ridge estimates $\boldsymbol{\beta}_g^{\text{deconv}}$ to verify robustness against overlapping rings.
  5. Aggregate per locus $g$ across edited cells, subtract safe-harbour NTC shift $\Delta \bar{\mathbf{y}}_{\text{NTC}}$, and apply *Systema* centroid subtraction ($\Delta \tilde{\mathbf{y}}_g = \Delta \bar{\mathbf{y}}_g - \frac{1}{17}\sum_{g'} \Delta \bar{\mathbf{y}}_{g'}$).
* **Mandatory Assertions:**
  * User-calibrated cis-QC gate: primary cells have `n_targeting_guides == 1`; all-guide cells are sensitivity only. Lrrk2 must satisfy all three requirements: benchmark DEG rank <=4 of 17, >=100 benchmark DEGs (stratified p<0.05 and |log2FC|>0.5), and >=25 DEGs at stratified BH FDR <0.10. Use subtype/mouse-matched safe-harbour controls (fallback to `is_clean_control` only when safe-harbour n<10), test genes detected in >=5% of the evaluated union, and use cell-level van Elteren or NB-GLM inference blocked by `(mouse_id, cell_type)`. This QC uses all eligible single-target centers, independent of the trans annulus filter. Add a non-gating Lrrk2 sensitivity row for CA1_Pyr/CA3_Pyr/DG_Granule/Interneuron, mapped from the four user-requested neuronal aliases; exclude that row from the 17-locus ranks. Do not hardcode expected cell counts.
  * `assert np.allclose(trans_systema.mean(axis=0), 0.0, atol=1e-5)`
* **Prompt for GPT 6.1 Sol:**
```text
Execute Task T02 (`src/t02_ground_truth.py`).
1. Load `data/processed/hippo_curated.h5ad`.
2. Implement Receiver Ring Purification (`guide_umi_count == 0` AND `is_perturbed == False`) and Spatial Tropism Annulus Matching (100-250 um annulus, exact `cell_type` match, same `section_id`, zero guide-positive cells within 30 um and in control 15-NN rings). Drop centers with fewer than 10 eligible controls; radius expansion is forbidden. The 30 um rule is for trans matching only: keep the original T01 train_ctrl/val_ctrl assignments, 80 um exclusion, graph and fitted denoisers byte-identical. Primary centers have n_targeting_guides==1; a safe-harbour co-guide is not a second knockout.
3. Retain the original mean-log-expression differences and exposure-ridge diagnostics on all graph types. Additionally save true pseudobulk log2FCs from precision-weighted pooled linear-normalized case and matched-control means (1e-6 pseudocount) on the primary knn_15 graph, for All, Neuronal and Glial receiver pools. Use the four requested neuronal aliases mapped to CA1_Pyr/CA3_Pyr/DG_Granule/Interneuron, and Astrocyte/Microglia/Oligodendrocyte/OPC for Glial. A pool needs >=5 case receivers and >=1 receiver in each of the ten unchanged control rings; empty lineage rings are non-estimable, never zero-imputed. Save per-center profiles and counts for blocked T03 aggregation.
4. Compute cis signatures/QC separately from spatial trans matching, using the user-amended single-target cell-level stratified estimator and gate above. Log BH FDR05, BH FDR10, and requested p/log2FC benchmark counts, plus all-guide sensitivity results. Primary trans signatures and T03 evaluation retain the strict annulus-matched single-target cohort.
5. Save `data/processed/ground_truth_trans.parquet` and `data/processed/ground_truth_cis.parquet`. Run all assertions.
```

#### Task `T03`: Split-Half Reproducibility Ceiling & Go/No-Go Reliability Stratification
* **Compute:** CPU | **Depends on:** `T02`
* **Objective:** Compute the split-half noise ceiling across independent mice/sections for each locus, apply Empirical Bayes Adaptive Shrinkage (ASH), and stratify the $17$ loci into `High-Reproducibility` vs. `Noise-Limited` tiers.
* **Mandatory Assertions:**
  * `assert (ceiling_df["r_ceil_full"] >= 0.0).all() and (ceiling_df["r_ceil_full"] <= 1.0).all()`
  * `assert (ceiling_df["tier"] == "High-Reproducibility").sum() >= 3` (Go/No-Go gate confirming sufficient reproducible loci for Phase 3–4 modeling).
* **Prompt for GPT 6.1 Sol:**
```text
Execute Task T03 (`src/t03_split_half_ceiling.py`).
1. Keep the three user-defined accession/animal blocks intact (four sections total) and enumerate disjoint halves containing all 17 targeting loci and NTC in both halves, separately by receiver pool. Never split an animal or impute a missing locus. Use the larger half for discovery, chosen by center counts without expression. For each of 50 bootstrap replicates, resample whole animals/sections within each half of every feasible base partition, calculate each partition's metrics and count adjustment, then average equally across partitions. Report feasible biological partitions separately; resamples are not additional biological replicates.
2. For each split and each locus g, compute the NTC-subtracted and Systema-centered trans-effect vectors independently in H1 and H2. Report all-gene raw and centered Spearman, Top-200 Spearman and Pearson, DE-weighted Top-200 Spearman, Top-2,000 training-control HVG Spearman, and directional sign precision for discovery-half FDR<0.05 genes. Choose the Top-200 panel and DE weights using the discovery half only; keep them fixed for that partition's bootstrap draws. Log unavailable sign precision as missing when no genes pass discovery FDR.
3. Apply the explicit user count adjustment to each locus/partition before averaging: p=n_A/(n_A+n_B); s=sqrt(p*(1-p)); rho_full=rho_split/(s+(1-s)*rho_split), using the nonnegative component of rho_split for physical reliability. Save signed rho_split, rho_full and their 50-bootstrap intervals. Save r_ceil_full=sqrt(rho_full) separately for correlation-score normalization. Retain ASH normal-mixture estimates and equal-split ASH ceilings as non-gating diagnostics, with block-bootstrap Fisher-z SDs (never SD/sqrt(50)). This count formula is an explicit user calibration rather than a guarantee that biological errors satisfy its assumptions.
4. A locus is high if the same animal-disjoint pool has rho_full>=0.25 AND rho_split>0.08; any All/Neuronal/Glial pool can qualify. Select the qualifying pool with largest rho_full, or report All if none qualifies. Save all 51 pool/locus results and a 17-row selected-pool table. This union is not a multiplicity-adjusted discovery claim. Require >=3 high loci; export their pools/normalizers to outputs/primary_evaluation_loci.json. Restrict primary ceiling-normalized metrics in Phases 2-4 to that manifest; report all 17 loci in supplements and retain SPAC-seq replication at T13.
5. Add a non-gating intra-Mouse-2 spatial sensitivity: fixed PCA-frame 1200 um cores with 300 um guard bands and checkerboard halves, annotated with anatomical-region composition. Retain centers only when the center, all ten controls and all receiver support cells stay inside the same core. Bootstrap whole cores; verify cross-half support distance >=300 um. Missing spatial loci stay non-estimable; any common-locus centroid is labeled explicitly and cannot qualify a primary high locus.
```

---

### Phase 2: Zero-Shot Observational Benchmark (Days 4–8, CPU/GPU)

#### Task `T04`: Mandatory Trivial, Linear-Niche, & Dissociated Baselines
* **Compute:** CPU | **Depends on:** `T03`
* **Objective:** Implement and score non-spatial and linear baselines so deep spatial models are judged against strict, realistic lower bounds:
  1. `Global-Mean`: Predicts unperturbed dataset mean neighbor expression ($\Delta \hat{y} = 0$).
  2. `Subtype-Mean`: Predicts receiver `cell_type` mean expression.
  3. `NCEM-Linear`: Linear ridge regression predicting receiver expression from center cell subtype + $15$-NN neighbor cell-type composition (`Fischer et al., 2023`).
  4. `NonSpatial-LinearCis`: Non-spatial linear covariance / scGEN-style shift applied independently to receiver cells (`Ahlmann-Eltze et al., 2025`).
  5. `TypeSwap-Clock`: Replaces perturbed center cell $u$ with the nearest unperturbed transcriptional state cluster (`Sun et al., 2024`).
* **Prompt for GPT 6.1 Sol:**
```text
Execute Task T04 (`src/t04_baselines.py`).
1. Train all baseline models strictly on `split == "train_ctrl"` (validating ridge alpha on `split == "val_ctrl"`).
2. Evaluate every baseline on the exact held-out perturbed neighborhoods using Systema-centered Pearson r, Spearman rho, Sign Precision, RMSE, and Ceiling-Normalized Efficiency `eta = r / r_ceil_full` (stratified by `High-Reproducibility` vs. `Noise-Limited` loci).
3. Save per-locus and aggregate baseline scores to `results/baselines_benchmark.parquet` and assert that `NCEM-Linear` outperforms `Global-Mean` on unperturbed reconstruction R^2 on `val_ctrl`.
```

#### Task `T05`: Train Observational Spatial Models (`Cellina`, `SpatialProp`, `RefSpatialVAE`)
* **Compute:** GPU | **Depends on:** `T01`
* **Objective:** Train three observational spatial models strictly on unperturbed control sections (`train_ctrl`), validating reconstruction and disentanglement on `val_ctrl`:
  1. `Cellina-Vanilla`: Dual-encoder `[z, s]` spatial VAE (`PMBio/cellina`) with adversarial domain forgetting on `cell_type` and `anatomical_zone`.
  2. `SpatialProp-Vanilla`: Graph propagation model (`abuendia/spatial-prop`) trained on `train_ctrl` graphs.
  3. `RefSpatialVAE-Vanilla`: Clean, modular PyTorch Geometric spatial VAE matching Cellina's `[z, s]` formulation for rapid architectural ablations in Phase 4.
* **Mandatory Assertions:**
  * User calibration (2026-11-15): `assert val_recon_pearson >= 0.85` on `val_ctrl`, using the predeclared full-gene validation pseudobulk mean Pearson. This is the sole T05 training sanity metric.
  * Log the relative zone-probe accuracy drop from intrinsic $z$ versus $[z,s]$, including the >=40% diagnostic flag, without blocking training or evaluation. Imperfect vanilla disentanglement is Failure Mode B. Retain the four existing model/fold checkpoints without retraining.
* **Prompt for GPT 6.1 Sol:**
```text
Execute Task T05 (`src/t05_train_observational_models.py`).
1. Implement a unified PyTorch wrapper interface (`SpatialCounterfactualModel`) with standardized methods `.encode(x, edge_index)`, `.decode(z, s)`, and `.predict_counterfactual(x_center, x_neighbors, edge_index)`.
2. Train `Cellina-Vanilla`, `SpatialProp-Vanilla`, and `RefSpatialVAE-Vanilla` strictly on `split == "train_ctrl"` using `knn_15` and top 2,000 HVGs (plus all 18 target genes and LIANA LR genes).
3. Monitor reconstruction loss, KL divergence, and adversarial zone-forgetting accuracy on `split == "val_ctrl"`. Save best checkpoints to `checkpoints/` and log disentanglement metrics to `logs/t05_training_audit.json`.
```

#### Task `T06`: Zero-Shot In Silico Knockout Benchmark (Hard Zeroing vs. Smooth Clamping)
* **Compute:** GPU | **Depends on:** `T03`, `T05`
* **Objective:** Run the zero-shot counterfactual protocol across all $17$ loci for all three trained observational models under both **Hard Zeroing** ($x_{u,g}^{\text{cf}} = 0$) and **Smooth Quantile Clamping** ($x_{u,g}^{\text{cf}} = q_{0.01}(x_g)$), computing ceiling-normalized gap $\eta_g$.
* **Prompt for GPT 6.1 Sol:**
```text
Execute Task T06 (`src/t06_zeroshot_benchmark.py`).
1. Load frozen checkpoints for `Cellina-Vanilla`, `SpatialProp-Vanilla`, and `RefSpatialVAE-Vanilla`.
2. For each of the 17 target genes g, intervene on the true edited center cells u (holding all non-target genes fixed), propagate through the spatial encoder/decoder to predict receiver ring shifts on `N_clean(u)`, and aggregate using the exact Task T02 tropism-matched protocol.
3. Evaluate both Hard Zeroing (`x_{u,g} = 0`) and Smooth Quantile Clamping (`1st percentile`).
4. Compute Systema-centered Pearson r, Spearman rho, Sign Precision, and Ceiling Efficiency `eta` for every model x locus pair, saving to `results/zeroshot_benchmark.parquet`.
```

---

### Phase 3: Mechanistic Failure Diagnosis (Days 9–12, GPU)

#### Task `T07`: Diagnostic A — Oracle-Cis & Subspace Swap Ablation
* **Compute:** GPU | **Depends on:** `T02`, `T06`
* **Objective:** Quantify how much zero-shot error stems from **Single-Gene Dilution** ($x_{u,g}=0$ leaving downstream ligands unchanged) by swapping in the empirical perturbed center-cell transcriptome $\bar{\mathbf{x}}_{c(u), g}^{\text{obs}}$, and decomposing that recovery into **Secretome/Surfaceome ($\mathcal{S}_{\text{LR}}$)** vs. **Intracellular ($\mathcal{S}_{\text{intra}}$)** swaps.
* **Mandatory Assertions:**
  * `assert oracle_cis_eta.mean() > naive_ko_eta.mean()` on `High-Reproducibility` loci (verifying that broken cis-propagation is a primary bottleneck).
* **Prompt for GPT 6.1 Sol:**
```text
Execute Task T07 (`src/t07_diag_oracle_cis.py`).
1. Using the frozen observational models from T05, run counterfactual inference under four center-cell interventions:
   (a) Naive-KO (`x_{u,g} = 0` only),
   (b) Full Oracle-Cis (`x_u` replaced by empirical perturbed subtype profile from T02),
   (c) Secretome-Only Oracle-Cis (only LIANA secreted/surface genes updated to empirical perturbed values),
   (d) Intracellular-Only Oracle-Cis (only non-LR intracellular genes updated).
2. Compute the Dilution Gap `1 - eta(Naive) / eta(Full Oracle-Cis)` per locus and plot the decomposition bar chart (`diagnostics/fig2a_oracle_cis.pdf`). Save tables to `diagnostics/oracle_cis_results.parquet`.
```

#### Task `T08`: Diagnostic B — Macro-Anatomical Manifold Collapse (Spectral Projection)
* **Compute:** GPU | **Depends on:** `T06`
* **Objective:** Prove mathematically that observational models over-allocate counterfactual shifts to low-frequency macro-anatomical zones (CA1/CA3/DG drift) rather than high-frequency local paracrine residuals.
* **Prompt for GPT 6.1 Sol:**
```text
Execute Task T08 (`src/t08_diag_spectral_collapse.py`).
1. Project each model's predicted counterfactual shift matrix `Delta_Y_hat` onto the orthonormal low-frequency spatial graph Laplacian basis `Phi_low` (first 16 eigenvectors, macro-anatomical scale > 200 um) vs. the orthogonal high-frequency complement `Phi_high`.
2. Compute the Macro-Energy Ratio `rho_macro = ||Phi_low Phi_low^T Delta_Y_hat||_F^2 / ||Delta_Y_hat||_F^2` and compare it directly against the empirical ground-truth `rho_macro` from T02.
3. Also fit a multinomial logistic classifier predicting `anatomical_zone` from `s_v` before and after neighbor perturbation to quantify false layer-switching rate. Save results to `diagnostics/spectral_collapse.parquet`.
```

#### Task `T09`: Diagnostic C — Cross-Cell Jacobian Attribution (Feature Leakage Audit)
* **Compute:** GPU | **Depends on:** `T05`
* **Objective:** Compute exact input-output cross-cell Jacobians $J_{v,u} = \partial \hat{\mathbf{y}}_v / \partial \mathbf{x}_u$ on `val_ctrl` edges and measure what fraction of gradient mass leaks through strictly intracellular housekeeping genes versus annotated LIANA secreted ligands and receptors.
* **Prompt for GPT 6.1 Sol:**
```text
Execute Task T09 (`src/t09_diag_jacobian.py`).
1. Sample 2,000 random edges (u, v) from `split == "val_ctrl"` (balanced across anatomical zones) and compute exact PyTorch autograd Jacobians `J_{v,u} = d(y_hat_v)/d(x_u)` for `Cellina-Vanilla` and `RefSpatialVAE-Vanilla`.
2. Compute the Signaling Attribution Ratio `SAR` (fraction of squared Frobenius gradient norm residing in LIANA secreted/surface ligand columns) and compare against the random baseline fraction `|S_LR| / G`.
3. Evaluate edge-level Jacobian attribution AUROC against expressed LIANA ligand-receptor pairs (specifically auditing Sparc, Lrp1, and Efna/Epha pathways). Save to `diagnostics/jacobian_attribution.parquet`.
```

---

### Phase 4: Modular Fixes, Ablation Ladder & Cross-Tissue Replication (Days 13–18, GPU)

#### Task `T10`: Fix 1 — Directed Denoised Cis-Propagation Operator ($\mathcal{T}_{\text{cis}}$)
* **Compute:** GPU | **Depends on:** `T07`
* **Objective:** Implement and validate two zero-spatial-label $\mathcal{T}_{\text{cis}}$ operators:
  1. `T_cis-Obs`: Sparse precision matrix (`GraphicalLassoCV`) estimated on `train_ctrl` denoised expression, masked by directed CollecTRI TF-target edges, evaluated at extreme lower-tail intervention $x_{u,g}^{\text{cf}} = \mu_g - 3\sigma_g$.
  2. `T_cis-scPrior`: Optional dissociated single-cell perturbation prior (linear covariance / ridge transfer from dissociated reference) for comparison against strictly spatial-observational `T_cis-Obs`.
* **Prompt for GPT 6.1 Sol:**
```text
Execute Task T10 (`src/t10_fix1_tcis.py`).
1. Fit `T_cis-Obs` strictly on `split == "train_ctrl"` using `layers["denoised"]` and directed CollecTRI regulon masks. Verify that intervening on `Srf` (`mu - 3*sigma`, clamped at zero) induces a finite, nonzero fitted shift on modeled downstream ligand/receptor features (`||Delta x_cis||_2 > 0`). Srf is the frozen primary locus with outgoing modeled regulatory edges. The pinned prior has no outgoing Lrrk2 edges.
2. Report coverage for all 17 loci. Mark loci without outgoing modeled CollecTRI edges non-estimable for `T_cis-Obs` and exclude them from its performance averages. Score the covered loci on held-out receivers against hard zeroing for Cellina, SpatialProp, and RefSpatialVAE. Track models without ready checkpoints as unrun. Report separately any results for `T_cis-scPrior` or supplementary loci, including Olig2. The sender sanity check establishes support for the intervention. The receiver scores measure its predictive performance.
3. Save checkpointed predictions and ablation step metrics to `results/ablation_step1_tcis.parquet`.
```

#### Task `T11`: Fix 2 — Coordinate-Invariant Basal Field Deconfounding + Orthogonality Loss
* **Compute:** GPU | **Depends on:** `T08`, `T10`
* **Objective:** Retrain `Cellina` and `RefSpatialVAE` conditioning the decoder on the coordinate-invariant macro-basis $b(s_v)$ (`obsm["macro_basis"]`) with batch cross-covariance orthogonality penalty $\mathcal{L}_{\text{orth}} = \lambda_{\text{orth}} \|\text{Cov}(s, b(s))\|_F^2$, plus a twin-matched local contrastive term pairing same-subtype cells within $150\;\mu\text{m}$ that differ naturally in ligand expression.
* **Mandatory Assertions:**
  * `assert post_fix_rho_macro < vanilla_rho_macro * 0.5` (confirming substantial reduction in false macro-anatomical drift).
* **Prompt for GPT 6.1 Sol:**
```text
Execute Task T11 (`src/t11_fix2_rff_deconfound.py`).
1. Modify `Cellina` and `RefSpatialVAE` decoders to accept `[z_v, s_v, b(s_v)]` where `b(s_v) = obsm["macro_basis"]` is frozen, and add the orthogonality loss `L_orth = lambda_orth * ||Cov(s, b(s))||_F^2` (sweep `lambda_orth` in `[0.1, 1.0, 5.0]` on `val_ctrl`).
2. Add Twin-Matched Contrastive regularization: within `train_ctrl`, pair cells of identical `cell_type` within 150 um that differ in neighborhood ligand expression, supervising `s_v` differences to predict local residual expression differences.
3. Evaluate `Vanilla + T_cis + BasalDeconfound` on the benchmark and verify reduced `rho_macro` and improved ceiling efficiency `eta`. Save to `results/ablation_step2_deconfound.parquet`.
```

#### Task `T12`: Fix 3 — Dropout-Safe Biophysical Ligand-Receptor Bottleneck
* **Compute:** GPU | **Depends on:** `T09`, `T11`
* **Objective:** Restrict spatial encoder message passing so neighbor cells $u \in \mathcal{N}(v)$ expose *only* annotated LIANA secretome/surfaceome channels $L_{u,l}$, gated by receiver subtype-smoothed receptor expression $\bar{R}_{c(v), l}$ and a learnable pathway-specific spatial decay kernel $\exp(-d_{uv}/\ell_l)$.
* **Mandatory Assertions:**
  * `assert post_fix_sar > 0.90` (confirming $>90\%$ of cross-cell Jacobian mass now flows strictly through valid ligand-receptor channels).
* **Prompt for GPT 6.1 Sol:**
```text
Execute Task T12 (`src/t12_fix3_lr_bottleneck.py`).
1. Implement the Dropout-Safe Biophysical LR Bottleneck layer:
   `m_{u->v, l} = L_{u,l} * sigmoid((R_bar_{c(v), l} - tau_R) / s_R) * exp(-d_{uv} / ell_l)`
   where `L_{u,l}` is single-cell neighbor ligand expression, `R_bar_{c(v), l}` is receiver subtype kNN-smoothed receptor expression estimated from `train_ctrl`, and `ell_l` is a learnable length scale initialized at 15 um (juxtacrine) or 50 um (secreted).
2. Apply Fix 3 to `Cellina`, `RefSpatialVAE`, and as an input-channel mask wrapper for `SpatialProp`.
3. Assemble the complete step-by-step ablation ladder (`Vanilla -> +T_cis -> +BasalDeconfound -> +LR_Bottleneck` vs. `Oracle-Cis Upper Bound`) and save to `results/ablation_ladder_summary.parquet`.
```

#### Task `T13`: Observational Identifiability Score $I(g)$ & SPAC-seq Cross-Tissue Replication
* **Compute:** GPU | **Depends on:** `T12`
* **Objective:** Validate the *a priori* Observational Identifiability Score $I(g)$ across the $17$ hippocampal loci and replicate the entire **Audit $\rightarrow$ Diagnose $\rightarrow$ Fix** ablation ladder on secondary SPAC-seq data (`data/raw/spac_seq.h5ad`) to establish cross-tissue generalization.
* **Prompt for GPT 6.1 Sol:**
```text
Execute Task T13 (`src/t13_identifiability_and_spacseq.py`).
1. Compute the Observational Identifiability Score `I(g)` strictly from `train_ctrl` for all 17 hippocampal loci and measure its Spearman and Pearson correlation with zero-shot ceiling efficiency `eta_g` (generating Figure 4A).
2. Run the full Audit -> Diagnose -> Fix pipeline (T01-T12) on `data/raw/spac_seq.h5ad` using slide/animal-held-out control splits, comparing our zero-shot causal wrapper against both Vanilla observational models and CONCERT's supervised reference ceiling.
3. Save final publication tables to `results/identifiability_scores.parquet` and `results/spac_seq_replication.parquet`.
```
