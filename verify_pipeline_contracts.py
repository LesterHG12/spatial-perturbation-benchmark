"""
verify_pipeline_contracts.py
Automated verification and Go/No-Go gate assertions for the experiment pipeline.
Run after each phase:
    python verify_pipeline_contracts.py --phase <1|2|3|4> --artifact_dir ./outputs
"""
import argparse
import json
import os
import sys
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from src.reliability import unequal_full_reliability, calibrated_high
from src.phase2_contracts import assert_benchmark_table, assert_phase2_execution_artifacts
from src.phase3_contracts import assert_phase3_artifacts


def assert_calibrated_ceiling_tables(artifact_dir: str) -> pd.DataFrame:
    """Recompute the revised same-pool decision from partition counts/metrics."""
    root = Path(artifact_dir)
    main = pd.read_csv(root / "phase1_split_half_ceiling.csv")
    pools = pd.read_csv(root / "phase1_split_half_ceiling_by_pool.csv")
    parts = pd.read_csv(root / "t03_independent_partition_metrics.csv")
    boot = pd.read_csv(root / "t03_bootstrap_metrics.csv")
    pboot = pd.read_csv(root / "t03_partition_bootstrap_metrics.csv")
    assert len(main)==17 and main.locus.is_unique
    assert len(pools)==51 and not pools.duplicated(["locus","receiver_pool"]).any()
    assert set(pools.receiver_pool)=={"All","Neuronal","Glial"}
    assert set(pools.locus)==set(main.locus)
    assert (parts.n_A>0).all() and (parts.n_B>0).all()
    assert np.allclose(parts.p,parts.n_A/(parts.n_A+parts.n_B))
    assert np.allclose(parts.rho_split,parts.spearman_de_weighted)
    assert np.allclose(parts.rho_full,unequal_full_reliability(parts.rho_split,parts.n_A,parts.n_B))
    for family in parts.centroid_loci:
        assert set(family.split(";"))==set(main.locus), "Gating Systema centroid must use all 17 loci"
    assert np.allclose(pboot.rho_full,unequal_full_reliability(pboot.rho_split,pboot.n_A,pboot.n_B))
    grouped_boot = pboot.groupby(["receiver_pool","locus","bootstrap_id"])[["rho_split","rho_full"]].mean().sort_index()
    saved_boot = boot.set_index(["receiver_pool","locus","bootstrap_id"])[["rho_split","rho_full"]].sort_index()
    assert np.allclose(grouped_boot,saved_boot), "Bootstrap corrections must precede partition averaging"
    for _, row in pools.iterrows():
        key = (parts.receiver_pool==row.receiver_pool)&(parts.locus==row.locus)
        if row.status=="estimable":
            local = parts[key]
            assert len(local)>0
            assert np.isclose(row.rho_split,local.rho_split.mean()) and np.isclose(row.rho_full,local.rho_full.mean())
            samples = boot[(boot.receiver_pool==row.receiver_pool)&(boot.locus==row.locus)]
            assert len(samples)==50 and samples.bootstrap_id.nunique()==50
            assert np.isfinite(samples[["rho_split","rho_full"]]).all().all()
            assert np.allclose([row.rho_full_ci_lower,row.rho_full_ci_upper],samples.rho_full.quantile([0.025,0.975]))
            assert np.allclose([row.r12_ci_lower,row.r12_ci_upper],samples.rho_split.quantile([0.025,0.975]))
            assert np.isclose(row.r_ceil_full,np.sqrt(row.rho_full))
        expected = row.status=="estimable" and bool(calibrated_high(row.rho_split,row.rho_full))
        assert (row.reliability_tier=="high")==expected, "Same-pool rho_full/rho_split decision mismatch"
    for _, row in main.iterrows():
        eligible = pools[(pools.locus==row.locus)&(pools.reliability_tier=="high")]
        expected_pool = eligible.sort_values("rho_full",ascending=False,kind="stable").iloc[0].receiver_pool if len(eligible) else "All"
        assert row.receiver_pool==expected_pool
        source = pools[(pools.locus==row.locus)&(pools.receiver_pool==expected_pool)].iloc[0]
        assert (row.reliability_tier=="high")==bool(len(eligible))
        assert row.ash_reliability_tier==row.reliability_tier, "Compatibility tier alias is stale"
        assert np.allclose([row.rho_split,row.rho_full,row.r_ceil_full],[source.rho_split,source.rho_full,source.r_ceil_full],equal_nan=True)
    return main


def assert_primary_evaluation_scope(artifact_dir: str, table: pd.DataFrame) -> None:
    """Ceiling-normalized primary metrics must use the verified locus and pool."""
    manifest = json.loads((Path(artifact_dir)/"primary_evaluation_loci.json").read_text())
    high,all_loci = set(manifest["high_loci"]),set(manifest["all_loci"])
    mapping = {row["locus"]:row["receiver_pool"] for row in manifest["primary_evaluation"]}
    assert {"locus","receiver_pool","evaluation_scope"}.issubset(table), "Missing primary/supplementary locus scope"
    primary = table[table.evaluation_scope=="primary_high"]
    assert len(primary)>0 and set(primary.locus)<=high, "Low-tier locus entered primary evaluation"
    assert all(mapping[row.locus]==row.receiver_pool for _,row in primary.iterrows()), "Unverified receiver pool in primary evaluation"
    grouping = [key for key in ["model","intervention"] if key in table]
    groups = table.groupby(grouping) if grouping else [("all",table)]
    for _, group in groups:
        assert set(group[group.evaluation_scope=="primary_high"].locus)==high, "Missing verified primary locus"
        assert set(group[group.evaluation_scope=="supplementary_all"].locus)==all_loci, "Supplementary results must retain all 17 loci"


def assert_t02_cis_qc(artifact_dir: str) -> None:
    """User-amended cis sanity gate, independent of trans spatial matching and T03."""
    table = pd.read_csv(os.path.join(artifact_dir, "t02_cis_qc.csv"))
    assert "cohort" in table, "Missing cohort labels in cis QC"
    table = table[table.cohort == "single_targeting_guide_primary"]
    required = {"locus", "n_centers_all", "n_genes_tested", "n_degs_fdr05", "n_degs_fdr10", "n_degs_benchmark"}
    assert required.issubset(table.columns), "Missing cell-level cis-QC columns"
    assert len(table) == 17 and table.locus.is_unique and "Lrrk2" in set(table.locus), "Need 17 single-targeting-guide primary loci"
    assert (table["cohort"] == "single_targeting_guide_primary").all(), "Primary cis QC must use single-targeting-guide cells"
    assert (table["n_multitarget_centers"] == 0).all(), "Multi-target cells entered primary cis QC"
    assert (table.n_genes_tested > 0).all() and (table.n_centers_all > 0).all()
    row = table.set_index("locus").loc["Lrrk2"]
    benchmark_rank = table.set_index("locus").n_degs_benchmark.rank(ascending=False, method="min").loc["Lrrk2"]
    assert benchmark_rank <= 4 and row.n_degs_benchmark >= 100 and row.n_degs_fdr10 >= 25, (
        f"T02 CIS STOP: Lrrk2 benchmark rank={benchmark_rank}, benchmark DEGs={row.n_degs_benchmark}, FDR10 DEGs={row.n_degs_fdr10}; need rank<=4, benchmark>=100 and FDR10>=25"
    )
    print("[PASS] Updated cell-level stratified T02 cis-QC gate verified.")


def assert_phase1_ground_truth(artifact_dir: str) -> None:
    """Enforces clean-niche matching, guide-negative receivers, and split-half ceiling gates."""
    assert_t02_cis_qc(artifact_dir)
    ceiling_path = os.path.join(artifact_dir, "phase1_split_half_ceiling.csv")
    meta_path = os.path.join(artifact_dir, "phase1_pair_manifest.parquet")
    assert os.path.exists(ceiling_path), f"Missing {ceiling_path}"
    assert os.path.exists(meta_path), f"Missing {meta_path}"

    df_ceil = assert_calibrated_ceiling_tables(artifact_dir)
    required_cols = {
        "locus",
        "n_edited_cells",
        "spearman_raw",
        "spearman_systema_residual",
        "spearman_de_weighted",
        "ash_reliability_tier",
    }
    missing = required_cols - set(df_ceil.columns)
    assert not missing, f"Missing columns in split-half table: {missing}"
    assert not df_ceil["spearman_de_weighted"].isna().all(), "All DE-weighted correlations are NaN!"

    assert len(df_ceil) == 17 and df_ceil.locus.is_unique
    assert np.isfinite(df_ceil["ash_r12"]).all(), "Non-finite ASH reliability estimate"
    assert np.allclose(df_ceil.r_ceil_full,np.sqrt(df_ceil.rho_full))

    df_pairs = pd.read_parquet(meta_path)
    assert len(df_pairs) > 0
    assert (df_pairs["receiver_guide_umi"] == 0).all(), (
        "DATA LEAKAGE: Guide-positive cells included in receiver ring!"
    )
    assert not df_pairs["receiver_is_perturbed"].any(), "Perturbed cell included in a receiver ring"
    dists = df_pairs["centroid_to_control_dist_um"].values
    assert np.all((dists >= 100.0) & (dists <= 250.0)), (
        f"Matched control distance out of [100, 250] um bounds: min={dists.min()}, max={dists.max()}"
    )
    assert (df_pairs["control_niche_perturbed_count_30um"] == 0).all(), (
        "CONFOUNDING ERROR: Matched trans controls have perturbed cells within 30 um!"
    )
    assert (df_pairs.control_min_dist_to_guide_um>30.0).all(), "Trans control at or inside 30um boundary"
    assert (df_pairs.control_ring_guide_positive_count==0).all(), "Guide-positive cell in a control 15-NN ring"
    assert (df_pairs.center_n_targeting_guides<=1).all(), "Co-targeted center entered primary trans estimates"
    lock = json.loads((Path(artifact_dir)/"t03_observational_split_lock.json").read_text())
    for path,expected in lock["sha256"].items():
        with open(path.replace(chr(92), "/"), "rb") as stream:
            assert hashlib.file_digest(stream,"sha256").hexdigest()==expected,f"T01 split/denoiser changed: {path}"
    split = pd.read_csv(Path(artifact_dir)/"t03_split_manifest.csv")
    assert (split.mouse_overlap==0).all(), "Animal overlap in gating split"
    spatial = json.loads((Path(artifact_dir)/"t03_ceiling_audit.json").read_text())["spatial_mouse2_sensitivity"]
    assert spatial["gating"] is False
    if spatial["min_cross_half_support_distance_um"] is not None:
        assert spatial["min_cross_half_support_distance_um"]>=300.0-1e-6
    manifest = json.loads((Path(artifact_dir)/"primary_evaluation_loci.json").read_text())
    high_tier = df_ceil[df_ceil["reliability_tier"] == "high"]
    assert set(manifest["high_loci"])==set(high_tier.locus)
    assert len(high_tier) >= 3, (
        f"STOP GATE TRIGGERED: Only {len(high_tier)} high-reproducibility loci found (need >= 3). "
        "Receiver/annulus guards passed; no GPU may be provisioned."
    )
    print("[PASS] Phase 1 contracts verified: clean niches, guide-free receivers, and >=3 high-tier loci.")


def assert_clean_niche_audit(audit: dict) -> None:
    """Enforces the user-amended animal-blocked clean-niche subgraph split."""
    train_mice = set(audit["train_mice"])
    test_mice = set(audit["test_pert_mice"])
    assert train_mice and test_mice, "Empty train or perturbation-test animal set"
    assert not (train_mice & test_mice), (
        f"FATAL ANIMAL LEAKAGE: Animals appear in both train and perturbation test: {train_mice & test_mice}"
    )
    assert audit["train_targeting_guide_cells"] == 0, (
        f"FATAL ZERO-SHOT VIOLATION: {audit['train_targeting_guide_cells']} targeting-guide cells found in train set!"
    )
    node_dists = np.atleast_1d(np.asarray(audit["train_min_dist_to_targeting_um"], dtype=float))
    edge_dists = np.atleast_1d(np.asarray(audit["train_edge_min_dist_to_targeting_um"], dtype=float))
    assert node_dists.size and not np.isnan(node_dists).any() and (node_dists > 80.0).all(), (
        "CONTAMINATED TRAIN NODES: Every training node must be strictly farther than 80 um from targeting cells"
    )
    assert edge_dists.size and not np.isnan(edge_dists).any() and (edge_dists > 80.0).all(), (
        "CONTAMINATED TRAIN EDGES: Both endpoints of every training edge must be strictly farther than 80 um from targeting cells"
    )
    assert audit["train_edges_touching_targeting_or_exposed_cells"] == 0, "Training graph touches an ineligible node"
    assert audit["n_train_nodes"] > 0 and audit["n_train_edges"] > 0, "Empty training subgraph"
    for fold in audit.get("leave_one_mouse_out_audits", []):
        assert not (set(fold["train_mice"]) & set(fold["test_pert_mice"])), "Animal leakage in a rotation"
        assert fold["train_targeting_guide_cells"] == 0, "Targeting-guide cell in a rotation's training set"
        assert fold["train_min_dist_to_targeting_um"] > 80.0, "Exposed control node in a rotation"
        assert fold["train_edge_min_dist_to_targeting_um"] > 80.0, "Exposed training edge in a rotation"
        assert fold.get("train_edges_touching_targeting_or_exposed_cells",0)==0, "Exposed training graph in a rotation"


def assert_phase2_zero_shot_splits(artifact_dir: str,require_teardown=True) -> None:
    """Require the full benchmark and actual GPU execution/teardown evidence."""
    root=Path(artifact_dir)
    split_path=root/"phase2_split_audit.json"
    bench_path=root/"phase2_zero_shot_metrics.csv"
    assert split_path.is_file(),f"Missing {split_path}"
    assert_clean_niche_audit(json.loads(split_path.read_text()))
    assert bench_path.is_file(),f"Missing {bench_path}: Phase 2 predictions and scoring are incomplete"
    df_bench=pd.read_csv(bench_path)
    assert_primary_evaluation_scope(artifact_dir,df_bench)
    manifest=json.loads((root/"primary_evaluation_loci.json").read_text())
    assert_benchmark_table(df_bench,manifest)
    assert_phase2_execution_artifacts(root,require_teardown=require_teardown)
    print("[PASS] Phase 2 scientific contracts: clean animal-blocked splits, nine models, three interventions, reconstruction >=0.85, zone probes logged.")
    print("[PASS] Pod teardown verified." if require_teardown else "[DEFERRED] Lifecycle checks run locally after the authorized combined Phase 2/3 pod session.")


def assert_phase3_diagnostics(artifact_dir: str) -> None:
    """Verifies Oracle-Cis swap, RFF spectral decomposition, and Jacobian attribution artifacts."""
    diag_path = os.path.join(artifact_dir, "phase3_diagnostics_summary.json")
    assert os.path.exists(diag_path), f"Missing {diag_path}"
    with open(diag_path) as f:
        diag = json.load(f)
    evaluation = json.loads((Path(artifact_dir)/"primary_evaluation_loci.json").read_text())
    assert set(diag["primary_evaluation_loci"])==set(evaluation["high_loci"]), "Primary diagnostics include unverified loci"
    assert set(diag["supplementary_loci"])==set(evaluation["all_loci"]), "Missing all-locus diagnostic supplement"

    for key in ["oracle_cis_gain_pct_ceiling", "macro_rff_energy_fraction", "intracellular_jacobian_mass_fraction"]:
        assert key in diag, f"Missing diagnostic metric: {key}"
        val = diag[key]
        assert np.isfinite(val), f"Non-finite value for {key}: {val}"

    assert 0.0 <= diag["macro_rff_energy_fraction"] <= 1.0
    assert 0.0 <= diag["intracellular_jacobian_mass_fraction"] <= 1.0
    assert_phase3_artifacts(artifact_dir)
    assert diag["oracle_cis_gain_pct_ceiling"]>0, "T07 protocol hypothesis gate failed: mean Oracle-Cis did not exceed naive KO; measured diagnostics remain saved"
    print("[PASS] Phase 3 mechanistic diagnostic metrics verified.")


def assert_phase4_ablation_ladder(artifact_dir: str) -> None:
    """Verify the hippocampal ablation ladder and mouse-disjoint scoring artifacts."""
    ladder_path = os.path.join(artifact_dir, "phase4_ablation_ladder.csv")
    assert os.path.exists(ladder_path), f"Missing {ladder_path}"
    df = pd.read_csv(ladder_path)
    evaluation = json.loads((Path(artifact_dir)/"primary_evaluation_loci.json").read_text())
    assert "primary_evaluation_loci" in df and "supplementary_loci" in df
    assert all(set(json.loads(value))==set(evaluation["high_loci"]) for value in df.primary_evaluation_loci)
    assert all(set(json.loads(value))==set(evaluation["all_loci"]) for value in df.supplementary_loci)

    expected_stages = [
        "0_Vanilla_Observational",
        "1_Plus_T_cis",
        "2_Plus_Macro_Deconfounding",
        "3_Plus_Biophysical_LR_Bottleneck",
        "4_Oracle_Cis_Upper_Bound",
    ]
    missing = set(expected_stages) - set(df["stage"].unique())
    assert not missing, f"Missing ablation stages: {missing}"
    metrics = ["de_weighted_primary", "all_gene_systema_rho", "out_of_mouse_de_rho"]
    assert np.isfinite(df[[*metrics, "pct_ceiling_recovered"]].to_numpy()).all()
    assert (df[metrics].abs() <= 1 + 1e-12).all().all()
    np.testing.assert_allclose(df.pct_ceiling_recovered, 100 * df.de_weighted_primary / df.r_ceil_full)
    assert set(df.heldout_mouse) == {"GSM9659883"}
    models = {"cellina_mlp", "cellina_gat", "refspatialvae"}
    expected_loci = set(evaluation["high_loci"]) | {"Lrrk2"}
    assert set(df.model) == models and set(df.locus) == expected_loci
    assert not df.duplicated(["model", "arm", "backbone", "intervention", "locus"]).any()
    for model in models:
        head = df[df.model.eq(model)]
        expected_arms = {"Vanilla", "T_cis", "T11", "T12a", "Oracle Full", "Oracle Secretome"}
        if model in {"cellina_mlp", "refspatialvae"}:
            expected_arms.add("T12b")
        main = head[head.main_ladder]
        assert set(main.arm) == expected_arms
        assert all(set(group.locus) == expected_loci and len(group) == len(expected_loci)
                   for _, group in main.groupby("arm"))
        mask = head[head.arm.eq("T12a")]
        for backbone in ("vanilla", "t11"):
            for method in ("hard_zero", "tcis_broad", "oracle_full", "oracle_secretome_surfaceome"):
                assert set(mask.loc[mask.backbone.eq(backbone) & mask.intervention.eq(method), "locus"]) == expected_loci
    root = Path(artifact_dir)
    final = root / "phase4_final"
    panels = pd.read_csv(final / "out_of_mouse_de_panels.csv")
    assert len(panels) == 51 and not panels.duplicated(["locus", "receiver_pool"]).any()
    assert all(set(part.split("_section")[0] for part in groups.split(";")) == {"GSM8449354", "GSM9659884"}
               for groups in panels.discovery_sections)
    assert all(len(genes.split(";")) == 200 for genes in panels.genes)
    ident = pd.read_csv(root / "phase4_identifiability_score.csv")
    assert len(ident) == 17 and set(ident.locus) == set(evaluation["all_loci"])
    assert ident.n_train_ctrl.eq(96300).all()
    assert set(ident.loc[ident.has_directed_regulon, "locus"]) == {"Srf", "Olig2"}
    assert np.isfinite(ident.I_g).all()
    for name in ("fig1_ceiling_and_baselines", "fig2_mechanistic_diagnosis",
                 "fig3_ablation_ladder", "fig4_identifiability_limit"):
        with (root / "paper_figures" / f"{name}.pdf").open("rb") as figure:
            assert figure.read(5) == b"%PDF-"
    audit = json.loads((final / "phase4_completion_audit.json").read_text())
    assert audit["device"] == "cpu"
    assert all(item["gradient_sar"]["lr_only_structural_fraction_if_nonzero"] > .90
               for item in audit["timings"].values())
    print("[PASS] Phase 4 hippocampal ablation ladder, scoring and figures verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, required=True, choices=[1, 2, 3, 4])
    parser.add_argument("--artifact_dir", type=str, default="./outputs")
    parser.add_argument("--in_pod_phase_gate",action="store_true",help="Phase 2 scientific gate before Phase 3 in the same allocation; defer final lifecycle checks")
    args = parser.parse_args()

    dispatch = {
        1: assert_phase1_ground_truth,
        2: assert_phase2_zero_shot_splits,
        3: assert_phase3_diagnostics,
        4: assert_phase4_ablation_ladder,
    }
    if args.in_pod_phase_gate:
        assert args.phase==2
        assert_phase2_zero_shot_splits(args.artifact_dir,require_teardown=False)
    else:dispatch[args.phase](args.artifact_dir)
