"""Phase 2 completion checks; no GPU imports or resource mutations."""
import hashlib
import json
from pathlib import Path
import numpy as np
from src.t05_quality import assert_training_sanity


REQUIRED_MODELS={"global_mean","receiver_type_mean","systema_pan_centroid","linear_ncem",
                 "linear_cis_shift","vanilla_cellina","vanilla_cellina_gat",
                 "vanilla_spatialprop_raw","vanilla_spatialprop_tempered"}
INTERVENTIONS={"hard_zero","quantile_01","type_swap"}
FOLDS={"GSM8449354","GSM9659883","GSM9659884"}
NATIVE_MODELS={"cellina_mlp","cellina_gat","spatialprop"}


def assert_benchmark_table(table,manifest):
    required={"model","intervention","locus","receiver_pool","evaluation_scope","spearman_raw",
              "spearman_de_weighted","directional_sign_precision_fdr05","r_ceil_full",
              "ceiling_normalized_score","diagnostic_only_lrrk2","uses_test_response_labels"}
    assert required<=set(table),f"Missing Phase 2 metric columns: {required-set(table)}"
    assert REQUIRED_MODELS<=set(table.model),f"Missing mandatory Phase 2 models: {REQUIRED_MODELS-set(table.model)}"
    assert set(table.intervention)==INTERVENTIONS,"Missing or unrecognized counterfactual intervention"
    assert not table.duplicated(["model","intervention","locus","evaluation_scope"]).any(),"Duplicate benchmark rows"
    assert set(table.evaluation_scope)=={"primary_high","supplementary_all"},"Unrecognized evaluation scope"
    high,all_loci=set(manifest["high_loci"]),set(manifest["all_loci"])
    for model,group in table.groupby("model"):
        assert set(group.intervention)==INTERVENTIONS,f"Missing intervention for {model}"
        for method,subset in group.groupby("intervention"):
            primary=subset[subset.evaluation_scope=="primary_high"]
            supplement=subset[subset.evaluation_scope=="supplementary_all"]
            assert set(primary.locus)==high,f"Missing primary locus for {model}/{method}"
            assert set(supplement.locus)==all_loci,f"Missing supplementary locus for {model}/{method}"
            assert "Lrrk2" in set(supplement.locus),"Missing Oracle-Cis diagnostic predictions"
    for name in ["spearman_raw","spearman_de_weighted"]:
        values=table[name].to_numpy(float)
        assert np.isfinite(values).all() and (np.abs(values)<=1+1e-8).all(),f"Invalid correlation in {name}"
    finite=table.directional_sign_precision_fdr05.dropna().to_numpy(float)
    assert np.isfinite(finite).all() and ((finite>=0)&(finite<=1)).all(),"Invalid directional sign precision"
    primary=table[table.evaluation_scope=="primary_high"]
    normalizers={row["locus"]:float(row["r_ceil_full"]) for row in manifest["primary_evaluation"]}
    expected=primary.locus.map(normalizers).to_numpy(float)
    assert np.isfinite(expected).all() and (expected>0).all(),"Missing primary ceiling"
    assert np.allclose(primary.r_ceil_full,expected),"Approved primary ceiling normalizer changed"
    assert np.allclose(primary.ceiling_normalized_score,primary.spearman_de_weighted/expected),"Incorrect ceiling-normalized score"
    assert np.array_equal(table.diagnostic_only_lrrk2.to_numpy(),(table.locus=="Lrrk2").to_numpy()),"Incorrect Lrrk2 diagnostic labels"
    assert np.array_equal(table.uses_test_response_labels.to_numpy(),(table.model=="systema_pan_centroid").to_numpy()),"Test-derived centroid must be labeled diagnostic"


def assert_phase2_execution_artifacts(root,require_teardown=True):
    root=Path(root)
    def read(name):
        path=root/name
        assert path.is_file(),f"Missing Phase 2 execution artifact: {path}"
        return json.loads(path.read_text())
    hygiene=read("phase2_pre_pod_hygiene.json")
    digest=hashlib.sha256((root/"primary_evaluation_loci.json").read_bytes()).hexdigest()
    assert digest==hygiene["primary_evaluation_manifest_sha256_unchanged"],"Approved primary manifest changed"
    assert len(hygiene["ci_verified_11_loci"])==11 and "Cfap410" not in hygiene["ci_verified_11_loci"]
    inputs=read("phase2_input_audit.json")
    assert inputs["n_matched_centers"]==1807 and inputs["phase3_prediction_locus"]=="Lrrk2"
    folds={row["heldout_mouse"]:row for row in inputs["folds"]}
    assert set(folds)==FOLDS,"Incomplete animal-blocked rotations"
    assert folds["GSM9659883"]["train_nodes"]==96300 and folds["GSM9659883"]["val_nodes"]==77816
    baseline=read("t04_baseline_fit_audit.json")
    assert {row["heldout_mouse"] for row in baseline["folds"]}==FOLDS
    for fold in baseline["folds"]:
        assert fold["train_targeting_guide_cells"]==0
        assert fold["val_ncem_r2"]>fold["val_global_r2"],"Linear NCEM failed the held-out reconstruction sanity gate"
    environment=read("phase2_runtime_environment.json")
    assert environment["gpu_count"]==1 and environment["cuda"],"GPU execution not verified"
    total_cases={model:0 for model in NATIVE_MODELS|{"linear_cis_shift"}}
    lrrk2_cases=total_cases.copy()
    for heldout in FOLDS:
        for model in NATIVE_MODELS:
            audit=read(f"phase2_training/{model}_{heldout}_audit.json")
            assert audit["model"]==model and audit["heldout_mouse"]==heldout
            assert_training_sanity(audit)
            assert audit["train_cells"]==folds[heldout]["train_nodes"]
            assert audit["validation_cells"]==folds[heldout]["val_nodes"]
            assert audit["train_targeting_cells"]==0 and audit["train_graph_nodes_all_clean"] is True
            checkpoint=Path(audit["checkpoint"])
            if not checkpoint.is_absolute():checkpoint=root.parent/checkpoint
            assert checkpoint.resolve().is_relative_to(root.resolve()),"Checkpoint outside artifact directory"
            assert checkpoint.is_file() and checkpoint.stat().st_size>0,"Missing fitted model checkpoint"
        for model in NATIVE_MODELS|{"linear_cis_shift"}:
            prediction=read(f"phase2_training/{model}_{heldout}_prediction_audit.json")
            assert prediction["all_17_targeting_loci_predicted"] is True
            assert prediction["n_output_genes"]==inputs["n_all_genes"]
            assert (root/f"phase2_receiver_deltas/{model}_{heldout}.h5").is_file(),"Missing receiver predictions"
            total_cases[model]+=prediction["n_case_centers"]
            lrrk2_cases[model]+=prediction["Lrrk2_centers_predicted"]
    assert all(count==inputs["n_matched_centers"] for count in total_cases.values()),"Not all matched centers were predicted"
    assert all(count>0 for count in lrrk2_cases.values()),"Missing Lrrk2 diagnostic predictions"
    if not require_teardown:
        completion=read("phase2_gpu_stage_completion.json")
        assert completion["training_complete"] and completion["predictions_complete"]
        return
    ledger=read("compute_ledger.json")
    assert ledger["cumulative_gpu_cost_usd"]<25 and ledger["cumulative_gpu_cost_usd"]<=ledger["hard_budget_usd"]
    assert ledger["pods"] and all(pod["status"]=="terminated" for pod in ledger["pods"]),"Pod teardown incomplete"
    assert all(pod["num_gpus"]==1 and pod["hourly_rate_usd"]<=2 and not pod["persistent_disks_or_volumes"] for pod in ledger["pods"])
    completed=[pod for pod in ledger["pods"] if pod.get("gpu_phase2_execution")=="completed"]
    assert completed and all(pod.get("hardware_shutdown_armed") is True for pod in completed),"Missing completed GPU execution with verified shutdown"
    inventory=read("phase2_final_pod_inventory.json")
    assert inventory["total_count"]==0 and inventory["pods"]==[],"Active Prime pods remain"
