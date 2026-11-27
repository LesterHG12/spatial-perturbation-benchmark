# Audit $\rightarrow$ Diagnose $\rightarrow$ Fix: Zero-Shot Spatial Perturbation Modeling

## 1. Executive Summary & ICML Positioning

**Execution calibration (explicit user revision, 2026-11-13):** T02 trans control exclusion is now 30 um, with guide-negative receivers, guide-free control 15-NN rings and 100-250 um exact-subtype annuli retained. This does not alter the T01 observational train/validation 80 um exclusion or any fitted denoiser. T03 gates on the user-specified unequal-count full reliability rho_full>=0.25 together with signed split correlation>0.08 in the same All/Neuronal/Glial receiver pool; ASH remains diagnostic. The correlation normalization ceiling is sqrt(rho_full). This revision supersedes the earlier raw-ASH >=0.25 gate below. It is a calibrated point-estimate union across three pools, not multiplicity-adjusted discovery, and Systema centering does not establish that all local spillover between 30 and 80 um is removed. The prior run is archived. Intra-Mouse-2 300 um guarded spatial splits are non-gating sensitivity only. Full equations and execution details are in experiment_spec.yaml and the updated execution protocol.

Framing this work as an **Audit $\rightarrow$ Diagnose $\rightarrow$ Fix** investigation provides a cohesive, falsifiable narrative for an ML venue such as ICML. Rather than proposing an unmotivated architecture or treating a low benchmark score as a dead end, the study establishes:

1. **Audit (Phase 1):** Current zero-shot observational spatial models (*Cellina*, *SpatialProp*, and virtual type-swap baselines) capture only a small fraction of the split-half biological reproducibility ceiling on *in vivo* Spatial Perturb-seq screens once viral tropism and systematic perturbation shifts are properly de-confounded.
2. **Diagnose (Phase 2):** Three targeted mechanistic ablations isolate *why* observational models fail mathematically: (a) **Single-Gene Dilution** ($99.9\%$ of the perturbed sender's feature vector remains wild-type), (b) **Macro-Anatomical Manifold Collapse** (the spatial latent $s$ encodes hippocampal layer identity rather than local paracrine contact), and (c) **Unconstrained Feature Leakage** (intracellular housekeeping genes propagate across graph edges).
3. **Fix (Phase 3):** Three lightweight, model-agnostic interventions—**Directed Cis-Propagation ($\mathcal{T}_{\text{cis}}$)**, **Coordinate-Invariant Basal Field Deconfounding**, and a **Dropout-Safe Ligand-Receptor Bottleneck**—map 1-to-1 onto the diagnosed failure modes and lift zero-shot performance monotonically toward the noise ceiling without training on spatial perturbation labels.

### Architectural Testbed Strategy
* **Primary White-Box Testbed (`Cellina` + `RefSpatialVAE`):** `Cellina` (`PMBio/cellina`) explicitly factorizes cell state into an intrinsic latent $z$ and a neighborhood latent $s \sim q(s \mid \mathcal{N}(v))$ via supervised adversarial disentanglement, making RFF/spectral macro-field conditioning and orthogonality regularization clean architectural additions. Running a minimal, self-contained PyTorch Geometric spatial VAE (`RefSpatialVAE`) in parallel prevents third-party repository friction from blocking ablation experiments.
* **Black-Box Generalization Testbed (`SpatialProp`):** `SpatialProp` (`abuendia/spatial-prop`) is evaluated both natively and wrapped with the input-space fixes ($\mathcal{T}_{\text{cis}}$ and the Ligand-Receptor input mask), demonstrating that our causal wrappers improve external models without requiring internal architectural rewrites.

---

## 2. Critical Methodological Audit & Five Essential Upgrades

Before dispatching GPT 6.1 Sol to execute the pipeline, **five subtle statistical and biological traps** in the initial proposal must be corrected. Left unaddressed, these issues will either collapse the $\mathcal{T}_{\text{cis}}$ operator to zero or artificially distort benchmark metrics.

### Critique 1: The "Stereo-seq Dropout Trap" in $\mathcal{T}_{\text{cis}}$ (Fix 1)
* **The Flaw in the Original Plan:** Estimating an unperturbed gene-gene precision matrix $\Theta = \Sigma^{-1}$ via Graphical Lasso and conditioning on raw $x_{u,g}^{\text{cf}} = 0$ assumes that $x_{u,g} = 0$ represents a strong loss-of-function perturbation. In Stereo-seq data, transcript capture efficiency is sparse ($85\%\text{--}95\%$ zeros for typical genes); thus, $x_{u,g} = 0$ is the **wild-type observational mode**, not an out-of-distribution knockout! Conditioning a Gaussian graphical model on $x_{u,g} = 0$ will yield $\mathbb{E}[\Delta x_{u,-g} \mid x_{u,g}=0] \approx \mathbf{0}$, completely failing to trigger downstream secreted ligands. Furthermore, an undirected precision matrix propagates updates both downstream (targets of $g$) and upstream (regulators of $g$), violating causal directionality ($\text{do}(X_g)$ should not alter upstream transcription factors).
* **The Methodological Upgrade:**
  1. **Denoised Extreme-Tail Intervention:** Compute $\mathcal{T}_{\text{cis}}$ on library-size-normalized, log1p-transformed, kNN/scVI-denoised expression $\tilde{x}_u$, and set the interventional target to an extreme lower-tail value $x_{u,g}^{\text{cf}} = \mu_g - \kappa \sigma_g$ (with $\kappa = 3.0$, clamped at $0$), matching the magnitude of true transcriptional loss-of-function.
  2. **Directed Regulatory Prior Masking:** Mask the precision/regression operator using curated directed transcription factor $\rightarrow$ target and signaling pathway graphs (e.g., CollecTRI / DoRothEA / OmniPath), restricting $\mathcal{T}_{\text{cis}}$ updates to genes downstream of target $g$.
  3. **Two-Tier Comparison:** Evaluate both (i) a **Strictly Observational $\mathcal{T}_{\text{cis}}$** (learned solely from unperturbed spatial tissue) and (ii) a **Dissociated Prior $\mathcal{T}_{\text{cis}}^{\text{sc}}$** (transferred from public dissociated single-cell Perturb-seq or foundation model embeddings), explicitly quantifying how much of the Oracle-Cis gap can be closed with vs. without external single-cell perturbation priors.

### Critique 2: Overlapping Perturbation Rings in a $2.1\%$ Sparse Screen
* **The Flaw in the Original Plan:** With $p = 0.021$ editing efficiency across $229,775$ cells, the probability that a $15$-nearest-neighbor ($15$-NN) ring around an edited cell $u$ contains *at least one other edited cell* is:
  $$P(\text{contaminated ring}) = 1 - (1 - 0.021)^{15} \approx 27.3\%$$
  If neighboring guide-positive cells (carrying either the same guide or a different guide) are included in the receiver ring $\mathcal{N}(u)$, strong cell-autonomous (*cis*) DEGs from adjacent edited cells will bleed into the estimated non-cell-autonomous (*trans*) ground truth!
* **The Methodological Upgrade:**
  1. **Receiver Ring Purification:** Define the clean receiver neighborhood $\mathcal{N}_{\text{clean}}(u) = \{v \in \mathcal{N}_{15}(u) : \text{guide}(v) = \text{Unassigned}\}$, strictly excluding all guide-positive cells (both targeting and safe-harbour) from receiver averages.
  2. **Multi-Guide Exposure Deconvolution:** For receiver cells adjacent to multiple edited cells, estimate locus-specific *trans* effects via spatial exposure ridge regression:
     $$y_v - \hat{y}_v^{(0)} = \sum_{u \in \mathcal{N}(v)} w_{uv} \boldsymbol{\beta}_{g(u)} + \boldsymbol{\epsilon}_v$$
     where $\hat{y}_v^{(0)}$ is the locally matched unperturbed baseline and $w_{uv} = \exp(-d_{uv}/\ell_0)$. This prevents co-localized guides from confounding each other's ground-truth signatures.

### Critique 3: Coordinate Generalization Failure & Latent Leakage in RFF Conditioning (Fix 2)
* **The Flaw in the Original Plan:** Conditioning the decoder on raw $(x,y)$ Random Fourier Features $b(s_v)$ fails when evaluating on **held-out tissue sections or mice**, because raw microscope coordinates $(x,y)$ do not share a common anatomical origin across slides. Moreover, simply concatenating $b(s_v)$ to the decoder $[z, s, b(s_v)]$ does *not* prevent the neighborhood encoder $q(s \mid \mathcal{N}(v))$ from continuing to encode macro-anatomical layer identity inside $s$.
* **The Methodological Upgrade:**
  1. **Coordinate-Invariant Macro-Basis:** Construct $b(s_v)$ from either (a) Allen Brain Atlas CCFv3 / STalign-registered canonical coordinates, or (b) the top $K=16$ low-frequency eigenvectors of the normalized spatial graph Laplacian $L_{\text{sym}} = I - D^{-1/2} A D^{-1/2}$ combined with smoothed macro-niche cell-type proportions ($r = 150\;\mu\text{m}$). Both representations are invariant to rigid slide translations/rotations across held-out mice.
  2. **Explicit Orthogonality Penalty:** Add a differentiable cross-covariance / Hilbert-Schmidt Independence Criterion (HSIC) penalty during training:
     $$\mathcal{L}_{\text{orth}} = \left\| \frac{1}{B} \tilde{S}^\top \tilde{\Phi}_b \right\|_F^2$$
     where $\tilde{S}$ and $\tilde{\Phi}_b$ are batch-centered matrices of $s_v$ and $b(s_v)$. This mathematically forces $s_v$ to encode only local residual variation orthogonal to macro-anatomy.

### Critique 4: Systematic Perturbation Bias & Attenuation in the Split-Half Ceiling
* **The Flaw in the Original Plan:** As demonstrated in *Systema* (Viñas Torné & Jiang, *Nat. Biotechnol.* 2025) and Ahlmann-Eltze et al. (*Nat. Methods* 2025), viral delivery and Cas9 activation induce a shared, non-specific transcriptional shift across all perturbed cells regardless of guide identity. Evaluating raw correlations over all genes inflates scores via this shared systematic shift. Additionally, normalizing model scores by the raw split-half correlation $r_{1,2}$ is biased downward because $r_{1,2}$ compares two half-sized noisy samples rather than a noiseless prediction against a half-sample.
* **The Methodological Upgrade:**
  1. **Systema Centroid-Subtracted Metrics:** Subtract the pan-perturbation centroid $\bar{\Delta}_{\text{pert}} = \frac{1}{|\mathcal{G}|}\sum_{g \in \mathcal{G}} \Delta y_g$ (and safe-harbour shift $\Delta y_{\text{NTC}}$) from both ground truth and predicted vectors prior to computing Pearson $r$, Spearman $\rho$, and Sign Precision.
  2. **Attenuation-Corrected Noise Ceiling:** When evaluating a deterministic model against a held-out half-dataset (or pooled dataset), compute the theoretical split-half correlation ceiling via the Spearman-Brown attenuation formula:
     $$r_{\text{ceil}}^{\text{half}} = \sqrt{\max(r_{1,2}, 0)}, \qquad r_{\text{ceil}}^{\text{full}} = \sqrt{\frac{2 \max(r_{1,2}, 0)}{1 + \max(r_{1,2}, 0)}}$$
     Report normalized ceiling efficiency $\eta_g = r_{\text{model}, g} / r_{\text{ceil}, g}$ strictly on reliable loci ($r_{1,2} \ge 0.25$ after Adaptive Shrinkage).

### Critique 5: Single-Cell Receptor Dropout in the Ligand-Receptor Bottleneck (Fix 3)
* **The Flaw in the Original Plan:** Gating edge messages by raw single-cell ligand and receptor counts ($L_{u,l} \cdot R_{v,l}$) fails in Stereo-seq because if receiver cell $v$ truly expresses *Lrp1* or *Epha4* at the protein level but happens to have $0$ captured UMIs in that bin, the biophysical gate collapses to zero.
* **The Methodological Upgrade:**
  1. **Asymmetric Denoising Gate:** Keep the perturbed neighbor's ligand expression $L_{u,l}$ at **single-cell resolution** (so individual perturbation variance is preserved), but gate it using **cell-type-level kNN-smoothed receptor expression** $\bar{R}_{c(v), l}$ estimated from unperturbed control cells of receiver subtype $c(v)$:
     $$m_{u \rightarrow v, l} = L_{u,l} \cdot \sigma\!\left(\frac{\bar{R}_{c(v), l} - \tau_R}{s_R}\right) \cdot \exp\!\left(-\frac{d_{uv}}{\ell_l}\right)$$
     where $\ell_l$ is a pathway-specific length scale (short $\ell_l \approx 15\;\mu\text{m}$ for juxtacrine ephrin-Eph contacts; broader $\ell_l \approx 60\;\mu\text{m}$ for secreted factors such as *Sparc* and *Lrp1* ligands).

---

## 3. Complete Mathematical Specification

### Phase 1: Ground-Truth Estimation & Noise Ceiling
1. **Multi-Scale Spatial Graphs:**
   * Primary benchmark graph $\mathcal{G}_{15}$: $15$-NN Euclidean graph on spatial coordinates $(x_i, y_i)$ matching BANKSY conventions.
   * Distance-stratified graphs: Juxtacrine contact graph $\mathcal{G}_{\text{contact}}$ ($d_{uv} \le 15\;\mu\text{m}$) and paracrine diffusion graph $\mathcal{G}_{\text{paracrine}}$ ($15\;\mu\text{m} < d_{uv} \le 80\;\mu\text{m}$).
2. **Tropism-Matched Non-Cell-Autonomous Ground Truth:**
   For each guide-positive cell $u$ of subtype $c(u)$ carrying perturbation $g \in \mathcal{G}$ ($17$ targeting loci + safe-harbour NTC):
   * Select $M = 10$ unedited control cells $\{u'_1, \dots, u'_M\}$ of the exact same subtype $c(u') = c(u)$ within an annulus $100\;\mu\text{m} \le d(u, u') \le 250\;\mu\text{m}$ on the same tissue section, requiring that $\mathcal{N}_{15}(u'_m)$ contains zero guide-positive cells.
   * Define the purified receiver ring response for edited cell $u$ as:
     $$\Delta \mathbf{y}_{\mathcal{N}(u)} = \frac{1}{|\mathcal{N}_{\text{clean}}(u)|} \sum_{v \in \mathcal{N}_{\text{clean}}(u)} \mathbf{y}_v - \frac{1}{M}\sum_{m=1}^M \frac{1}{|\mathcal{N}_{15}(u'_m)|} \sum_{w \in \mathcal{N}_{15}(u'_m)} \mathbf{y}_w$$
   * Aggregate across edited cells of locus $g$ via precision-weighted pseudobulk (or negative binomial mixed-effects model with mouse/section random intercepts) and subtract the safe-harbour NTC shift $\Delta \bar{\mathbf{y}}_{\text{NTC}}$ and pan-perturbation centroid $\bar{\boldsymbol{\Delta}}_{\text{pert}}$ (*Systema* centering).
3. **Split-Half Reproducibility Ceiling:**
   Partition mice/sections into disjoint halves $\mathcal{H}_1, \mathcal{H}_2$ (stratified by locus $g$). Compute split-half Pearson $r_{1,2}(g)$ and Spearman $\rho_{1,2}(g)$ across the top $200$ niche DEGs, apply Empirical Bayes Adaptive Shrinkage (ASH), and compute $r_{\text{ceil}}^{\text{full}}(g) = \sqrt{2\hat{r}_{1,2}(g) / (1 + \hat{r}_{1,2}(g))}$.

### Phase 2: Mechanistic Failure Diagnostics
1. **Diagnostic A — Oracle-Cis Swap ($\Delta_{\text{cis}}$ Dilution Gap):**
   Compare model predictions under:
   * **Naive Zeroing:** $\hat{\mathbf{y}}_v^{\text{naive}} = f_\theta\big(\mathbf{x}_v, \{ \mathbf{x}_u \odot \mathbf{1}_{-g} \}_{u \in \mathcal{N}(v)}\big)$
   * **Oracle-Cis Swap:** Replace $\mathbf{x}_u$ with the empirical mean perturbed center-cell vector $\bar{\mathbf{x}}_{c(u), g}^{\text{obs}}$ measured in the screen: $\hat{\mathbf{y}}_v^{\text{oracle}} = f_\theta\big(\mathbf{x}_v, \{ \bar{\mathbf{x}}_{c(u), g}^{\text{obs}} \}_{u \in \mathcal{N}(v)}\big)$.
   * **Subspace Oracle-Cis Swap:** Inject empirical shifts *only* in annotated secreted/surface genes ($\mathcal{L}_{\text{LR}}$) vs. *only* in intracellular genes ($\mathcal{L}_{\text{intra}}$).
   * **Diagnostic Metric:** $\text{Dilution Fraction} = 1 - \frac{\eta(\text{Naive})}{\eta(\text{Oracle-Cis})}$.
2. **Diagnostic B — Spatial Spectral Projection (Macro-Manifold Collapse):**
   Construct orthonormal spatial basis functions $\Phi_{\text{low}}$ (top $16$ graph Laplacian eigenvectors / low-frequency RFFs, wavelength $> 200\;\mu\text{m}$) and high-frequency local residuals $\Phi_{\text{high}} = I - \Phi_{\text{low}}\Phi_{\text{low}}^\top$. Decompose predicted counterfactual shift $\Delta \hat{Y}$ into low- and high-frequency energy:
   $$\rho_{\text{macro}} = \frac{\|\Phi_{\text{low}}\Phi_{\text{low}}^\top \Delta \hat{Y}\|_F^2}{\|\Delta \hat{Y}\|_F^2}$$
   Show that $\rho_{\text{macro}}^{\text{model}} \gg \rho_{\text{macro}}^{\text{empirical}}$ in a sparse $2.1\%$ screen.
3. **Diagnostic C — Cross-Cell Jacobian Attribution (Feature Leakage):**
   On unperturbed validation tissue, compute the cross-cell Jacobian $J_{v,u} = \frac{\partial \hat{\mathbf{y}}_v}{\partial \mathbf{x}_u} \in \mathbb{R}^{G \times G}$ for edges $(u, v) \in \mathcal{E}$. Compute the Signaling Attribution Ratio:
   $$\text{SAR} = \frac{\sum_{(u,v)\in\mathcal{E}} \| J_{v,u}[:, \mathcal{S}_{\text{LR}}] \|_F^2}{\sum_{(u,v)\in\mathcal{E}} \| J_{v,u} \|_F^2}$$
   and AUROC of edge-specific gradient norms against curated LIANA / CellChat ligand-receptor pairs (*Sparc*, *Lrp1*, *Efna/Epha*).

### Phase 3: Modular Fixes & Observational Identifiability Score
1. **Fix 1 ($\mathcal{T}_{\text{cis}}$):** Directed, denoised conditional expectation $\mathbf{x}_u^{\text{cis}} = \mathcal{T}_{\text{cis}}(\mathbf{x}_u, g)$ updating downstream co-regulated genes prior to spatial encoding.
2. **Fix 2 (Basal Spatial Field + Orthogonality):** Decoder conditioned on $[z_v, s_v, b(s_v)]$ trained with $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{ELBO}} + \lambda_{\text{adv}} \mathcal{L}_{\text{adv}} + \lambda_{\text{orth}} \|\text{Cov}(s, b(s))\|_F^2$.
3. **Fix 3 (Biophysical LR Bottleneck):** Neighbor encoder $q(s_v \mid \mathcal{N}(v))$ receives strictly ligand-receptor gated channels $m_{u \rightarrow v, l}$ with learnable pathway length scales $\ell_l$.
4. **Observational Identifiability Score $I(g)$:**
   Define an *a priori* predictability index for any target gene $g$ from unperturbed tissue alone:
   $$I(g) = \underbrace{\text{Var}_{\text{WT}}(\tilde{x}_g)}_{\text{intrinsic dynamic range}} \times \underbrace{\sum_{l \in \mathcal{S}_{\text{LR}}} \big|\text{Cov}_{\text{WT}}(\tilde{x}_g, \tilde{L}_l \mid c)\big| \cdot \bar{R}_{\mathcal{N}(c), l}}_{\text{cis-to-secretome coupling}} \times \underbrace{\left(1 - R^2(\tilde{x}_g \sim b(s))\right)}_{\text{non-macro-confounded fraction}}$$
   Hypothesize and verify that zero-shot ceiling efficiency $\eta_g$ correlates strongly ($r > 0.65$) with $I(g)$ across the $17$ loci.

---

## 4. Verified Literature & Codebase Foundations

All datasets, baseline architectures, evaluation metrics, and biological priors in this protocol are grounded in the following published and preprint works:

| Role in Study | Citation (Authors, Year, Title, Venue / Identifier) | Repository / Dataset Access |
| :--- | :--- | :--- |
| **Primary Benchmark Dataset** (Hippocampus Stereo-seq, $229,775$ cells, $18$ loci, $2.1\%$ editing, *Lrrk2*, *Srf*, *Sparc*, *Lrp1*, *Eph/ephrin*) | Shen, K., Seow, W. Y., Keng, C. T., Lim, M. G. L., Lim, D. S., Guo, K., Meliani, A., Bin Hajis, M. I., Wang, B., Prabhakar, S., Chen, K. H., & Chew, W. L. (2026). *Spatial perturb-seq: single-cell functional genomics within intact tissue architecture*. **Nature Communications**, `doi:10.1038/s41467-026-69677-6` (also `bioRxiv:2024.12.19.628843`). | Stereo-seq hippocampal Spatial Perturb-seq cohort ($3$ experiments, $4$ mice). |
| **Secondary Replication Dataset** (SPAC-seq) | Zhang, H., Zhang, Z., Wang, P., Xu, T., Chen, X., Zhao, Y., ... & Zeng, Z. (2026). *Uncovering spatially resolved functional genomics with CRISPR* (SPAC-seq). **PubMed: 42190664**. | SPAC-seq spatial CRISPR screen slides. |
| **Primary Observational Model** (Dual-encoder `[z, s]` VAE with supervised adversarial disentanglement & node counterfactuals) | Moeed, A., Schrod, S., Rohbeck, M., Bonder, M. J., Lutsik, P., Stegle, O., & Dimitrov, D. (2026). *Querying Counterfactuals on Tissue Graphs with Supervised Disentanglement* (**Cellina**). **arXiv:2606.08493**. | `github.com/PMBio/cellina` |
| **Secondary Observational Model & Causal Benchmark** | Sun, E. D., Buendia, A., Brunet, A., & Zou, J. (2025). *SpatialProp: tissue perturbation modeling with spatially resolved single-cell transcriptomics*. **bioRxiv:2025.11.30.691355**. | `github.com/abuendia/spatial-prop` & `github.com/sunericd/CausalInteractionBench` |
| **Supervised Spatial Reference & RFF Basal Field Motivation** | Lin, X., Kong, Z., Fu, B., Ghosh, S., Kellis, M., & Zitnik, M. (2025/2026). *Generative modeling of spatially resolved perturbation responses with CONCERT*. **bioRxiv:2025.11.08.686890**. | `github.com/mims-harvard/CONCERT` |
| **Systematic Perturbation Bias Removal** | Viñas Torné, R., & Jiang, L. / Brbić, M. (2025). *Systema: a framework for evaluating genetic perturbation response prediction beyond systematic variation*. **Nature Biotechnology**, 2025. | Centroid-subtracted $\Delta$ evaluation protocol. |
| **Linear & Noise-Ceiling Perturbation Benchmarking** | Ahlmann-Eltze, C., Huber, W., & Anders, S. (2025). *Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines*. **Nature Methods**, 22(8), 1657–1661. | Linear covariance / ridge perturbation baselines. |
| **Type-Swap Spatial Proximity Clocks** | Sun, E. D., Zhou, O. Y., Hauptschein, M., Rappoport, N., Xu, L., Navarro Negredo, P., Liu, L., Rando, T. A., Zou, J., & Brunet, A. (2024). *Spatial transcriptomic clocks reveal cell proximity effects in brain ageing*. **Nature**, `doi:10.1038/s41586-024-08334-8`. | Cluster / state-swap neighbor baseline. |
| **Spatial Graph & Linear Niche Baselines** | Singhal, V., Chou, N., Lee, J., et al. (2024). *BANKSY unifies cell typing and tissue domain segmentation for scalable spatial transcriptomics data analysis*. **Nature Genetics**, 56, 431–441. <br> Fischer, D. S., Schaar, A. C., & Theis, F. J. (2023). *Modeling intercellular communication in tissues using spatial graphs of cells* (**NCEM**). **Nature Biotechnology**, 41, 332–336. | `github.com/prabhakarlab/Banksy_py` <br> `github.com/theislab/ncem` |
| **Ligand-Receptor Consensus Databases** | Dimitrov, D., Türei, D., Garrido-Rodriguez, M., et al. (2022). *Comparison of methods and resources for cell-cell communication inference from single-cell RNA-Seq data* (**LIANA**). **Nature Communications**, 13, 3224. | `github.com/saezlab/liana-py` |
| **Empirical Bayes Shrinkage & Graphical Lasso** | Stephens, M. (2017). *False discovery rates: a new deal* (**ASH**). **Biostatistics**, 18(2), 275–294. <br> Friedman, J., Hastie, T., & Tibshirani, R. (2008). *Sparse inverse covariance estimation with the graphical lasso*. **Biostatistics**, 9(3), 432–441. | `ashr` / Python Empirical Bayes & `scikit-learn` `GraphicalLassoCV`. |
