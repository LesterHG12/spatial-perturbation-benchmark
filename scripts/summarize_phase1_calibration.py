"""Finalize reviewable Phase 1 documentation without changing any estimates."""
import json
from pathlib import Path
import pandas as pd
import yaml


def main():
    output = Path("outputs")
    table = pd.read_csv(output/"phase1_split_half_ceiling.csv")
    contract = json.loads((output/"phase1_contract_result.json").read_text())
    audit = json.loads((output/"t03_ceiling_audit.json").read_text())
    ledger = json.loads((output/"compute_ledger.json").read_text())
    assert contract["exit_code"]==0 and audit["n_high_reproducibility_loci"]>=3
    spec = yaml.safe_load(Path("experiment_spec.yaml").read_text())
    settings = spec["phase_1_ground_truth"]["reproducibility_ceiling"]
    manifest_path = output/"primary_evaluation_loci.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update({"ground_truth_path":settings["primary_ground_truth_path"],"prediction_units":settings["prediction_unit_contract"]})
    manifest_path.write_text(json.dumps(manifest,indent=2)+"\n")
    spatial_path = output/"t03_mouse2_spatial_sensitivity.csv"
    spatial = pd.read_csv(spatial_path)
    spatial["point_rule_satisfied"] = spatial.status.eq("estimable") & (spatial.rho_split>0.08) & (spatial.rho_full>=0.25)
    spatial["reliability_tier"] = "sensitivity_only"
    spatial["ash_reliability_tier"] = "sensitivity_only"
    spatial["tier"] = "Spatial-Sensitivity-Only"
    spatial.to_csv(spatial_path,index=False)
    audit.update({"primary_ground_truth_path":settings["primary_ground_truth_path"],
        "tier_fields":"reliability_tier is the calibrated gate; ash_reliability_tier is a compatibility alias; legacy_ash_reliability_tier reports the old diagnostic rule",
        "partition_aggregation":"rho_full is count-adjusted per partition using max(rho_split,0), then averaged; it need not equal transforming the displayed mean rho_split",
        "matching_retention_diagnostics":"outputs/t02_center_retention_diagnostics.csv"})
    for path in [output/"t03_ceiling_audit.json",Path("logs/t03_ceiling_audit.json")]:
        path.write_text(json.dumps(audit,indent=2)+"\n")
    resolved_path = Path("configs/resolved_execution.json")
    resolved = json.loads(resolved_path.read_text())
    resolved["trans_primary_ground_truth"] = settings["primary_ground_truth_path"]
    resolved["trans_prediction_units"] = settings["prediction_unit_contract"]
    resolved_path.write_text(json.dumps(resolved,indent=2)+"\n")
    embedded = Path("machine_readable_experiment_manifest_dag_and_acceptance_rubric.md").read_text(encoding="utf-8").split("```yaml\n",1)[1].split("\n```",1)[0]
    assert yaml.safe_load(embedded)==yaml.safe_load(Path("configs/experiment_manifest.yaml").read_text()), "Embedded and resolved manifest disagree"
    lines = ["# Audit-Diagnose-Fix execution state", "",
        "T00-T03 passed on local CPU under the explicit user calibration v2. Phase 1 verifier exited **0**, with **12/17 high loci** (>=3 required). T04-T13 have not started. No GPU pod has been provisioned; cumulative GPU spend is **$0.00**.", "",
        "## Calibrated T02 matching and cis QC", "",
        "Trans controls now require zero guide-positive cells within 30 um, ten exact-subtype controls on the same section in the 100-250 um annulus, and guide-free control 15-NN rings. Receivers must have guide_umi_count==0 and is_perturbed==False. No radius expansion is allowed. Primary centers carry exactly one targeting guide; a safe-harbour co-guide is allowed. Multi-target exposures remain a secondary ridge sensitivity.", "",
        "The all-neighbor 15-NN cohort has **1,807 centers: 1,759 targeting and 48 safe-harbour references**. Neuronal and Glial pools retain 810 and 399 centers. A lineage contrast needs >=5 case receivers and >=1 receiver in each of the same ten control rings; empty rings are not zero-imputed.", "",
        "Lrrk2 has 53 primary cis cells and 26 matched trans centers. Of the 53, 46 have ten uninfected exact-subtype annulus candidates, 42 also satisfy the 30 um exclusion, and 26 also have ten guide-free control 15-NN rings. See outputs/t02_center_retention_diagnostics.csv. The expectation of 40+ final matched centers was not imposed on the data.", "",
        "The stratified van Elteren cis estimator and its 80 um clean-control fallback pool are unchanged. Lrrk2 retains 120 benchmark DEGs, 33 FDR<0.10 DEGs and 6 FDR<0.05 DEGs, benchmark rank 1/17. It passes the calibrated rank<=4 AND benchmark>=100 AND FDR10>=25 gate. The requested four-subtype neuronal-only cis sensitivity has n=30, 161 benchmark DEGs, 22 FDR<0.10 and 2 FDR<0.05. All-guide n=95 is sensitivity only.", "",
        "## T03 method and results", "",
        "Primary effects are true log2FCs of precision-weighted pooled linear-normalized receiver/control means, with 1e-6 pseudocount. Original mean-log-expression differences and all graph diagnostics remain separately available. Do not mix these effect units during model evaluation.", "",
        "Each animal-disjoint half independently receives NTC subtraction and Systema centering over all 17 targeting loci. The larger half, selected by counts alone, supplies the Top-200 discovery panel and DE weights (absolute LFC / delta-method working SE). The working SE does not model ring overlap. All/Neuronal have 3 complete animal partitions; Glial has 2. For each of 50 bootstrap replicates, whole animals and whole sections within animals are resampled in every partition, with each partition corrected before averaging.", "",
        "For each locus/partition, p=n_A/(n_A+n_B), s=sqrt(p*(1-p)), and rho_full=r/(s+(1-s)*r), with r=max(signed split correlation,0). Signed rho_split is also retained. rho_full is reliability; sqrt(rho_full) is the correlation-score normalization ceiling. ASH is a diagnostic only. The backwards-compatible ash_reliability_tier field aliases the new gate; legacy_ash_reliability_tier retains the old ASH rule.", "",
        "A locus is high if the same receiver pool has rho_full>=0.25 AND rho_split>0.08; any of the three pools can qualify. The qualifying pool with greatest rho_full is selected; nonqualifying loci display All. This is an explicitly revised, selected-pool point-estimate criterion, not a multiplicity-adjusted biological discovery claim. Negative mean split correlation may coexist with positive mean full reliability because individual negative partition correlations are clamped before averaging.", "",
        "| Locus | Selected pool | n | rho_split | rho_full | 95% bootstrap interval for rho_full | Tier |",
        "|---|---|---:|---:|---:|---|---|"]
    for _,row in table.iterrows():
        lines.append(f"| {row.locus} | {row.receiver_pool} | {row.n_edited_cells} | {row.rho_split:.4f} | {row.rho_full:.4f} | [{row.rho_full_ci_lower:.4f}, {row.rho_full_ci_upper:.4f}] | {row.reliability_tier} |")
    lines += ["", "## Spatial sensitivity and independent replication limits", "",
        "The non-gating intra-Mouse-2 check uses fixed PCA-frame 1200 um spatial cores, 300 um guard bands, checkerboard halves and anatomical-region composition labels. Entire center/control/receiver support must remain inside one core; whole cores are bootstrapped. It retains 476 centers, with minimum cross-half support distance **320.7998 um**. The common-locus centroid and any non-estimable loci are explicitly labeled. Dpp6 and Rraga satisfy the point thresholds in this sensitivity; most other spatial split correlations are negative. The table labels every row sensitivity_only and reports point_rule_satisfied separately; these estimates cannot qualify a primary high locus.", "",
        "There are only three accession/animal blocks and four sections. Fifty bootstrap replicates are not additional independent animals. Some partitions contain only one or a few centers for a locus; intervals can be wide. Shared-centroid cross-locus dependence is not explicitly modeled by diagnostic ASH. The prescribed count adjustment does not establish that all biological errors satisfy its assumptions. Systema centering does not prove that local spillover between 30 and 80 um is removed.", "",
        "## Observational train/validation data remain unchanged", "",
        "SHA256 checks confirm the entire curated h5ad, all split manifests/audits and all three fitted denoisers remain byte-identical to the pre-calibration snapshot (outputs/t03_observational_split_lock.json). T01 clean training/validation nodes and edge endpoints still exceed 80 um from targeting cells. Training has 96,300 nodes and 1,420,036 directed edges, with minimum node/edge distance 80.0078125 um and zero targeting cells. Section clean-control counts remain 19,175, 17,345, 59,780 (train), and 77,816 (validation).", "",
        "Annotation uses inferred Allen 10x reference labels and BANKSY domains. Seven withheld-marker checks passed, but 161,139 labels remain low confidence and 129,688 anatomical regions are unresolved. Three accessions are the user-defined animal/sample blocks; unavailable individual-animal labels were not fabricated. One spatial singleton is retained raw and excluded from analysis. Use selective HDF5 reads for the large curated object.", "",
        "## Primary evaluation, artifacts and verification", "",
        "outputs/primary_evaluation_loci.json fixes the 12 primary loci, their verified receiver pools and sqrt(rho_full) normalizers. Phases 2-4 contracts reject low-tier primary loci and mismatched receiver pools, require all 17 loci in supplements, and retain SPAC-seq replication at T13. GPU provisioning has not begun.", "",
        "- outputs/phase1_split_half_ceiling.csv: selected-pool 17-locus table, counts, intervals, ASH diagnostics and ceilings.",
        "- outputs/phase1_split_half_ceiling_by_pool.csv: all 51 pool/locus estimates.",
        "- data/processed/ground_truth_trans_lineages.parquet: primary pooled log2FC ground truth for All/Neuronal/Glial.",
        "- data/processed/ground_truth_trans.parquet and ground_truth_trans_deconvolved.parquet: original effect-unit and exposure-ridge diagnostics, recomputed with 30 um matching.",
        "- outputs/phase1_pair_manifest.parquet and phase1_center_trans_profiles.h5: actual matched receivers/controls and sparse pooled expression profiles.",
        "- outputs/t03_independent_partition_metrics.csv and t03_partition_bootstrap_metrics.csv: per-partition actual n_A/n_B, p and corrections.",
        "- outputs/t03_bootstrap_metrics.csv, t03_split_manifest.csv and t03_discovery_gene_panels.csv: aggregate replicates, disjointness checks and discovery-only panels.",
        "- outputs/t03_mouse2_spatial_sensitivity.csv, t03_mouse2_spatial_blocks.csv and companion bootstrap/partition tables: non-gating spatial results.",
        "- outputs/t03_ceiling_audit.json and phase1_contract_result.json: method, source hashes and verifier exit 0.",
        "- outputs/fig1a_split_half_ceiling.pdf/.png: calibrated Figure 1A; model comparison panel remains pending T06.",
        "- outputs/history/t03_radius80_ash_gate_v1/: prior inputs, code, specifications and outputs retained.",
        "- outputs/run_metadata.json and compute_ledger.json: source/environment provenance and zero GPU runtime/cost.", "",
        "Validation: 29 statistical/contract tests passed (7 cis, 9 reliability, 4 receiver-pool/spatial, 1 pooled sufficient-statistics, 8 clean-split/evaluation-scope). The requested Phase 1 contract completed with exit code 0; T02 and T03 both passed. No model-performance or cross-tissue-replication result has been produced yet.", ""]
    Path("RUN_STATE.md").write_text("\n".join(lines),encoding="utf-8")
    (output/"phase1_calibration_report.md").write_text("\n".join(lines),encoding="utf-8")
    assert ledger["pods"]==[] and ledger["cumulative_gpu_cost_usd"]==0
    print(f"Saved calibrated Phase 1 report: {len(manifest['high_loci'])}/17 high; verifier exit {contract['exit_code']}; no GPU launched.")


if __name__=="__main__":
    main()
