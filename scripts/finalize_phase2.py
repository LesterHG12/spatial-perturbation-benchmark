"""Score and report actual local artifacts only after confirmed GPU teardown."""
from datetime import datetime,timezone
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.t05_quality import zone_diagnostic_flag


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs"
FOLDS=("GSM8449354","GSM9659883","GSM9659884")
MODELS=("cellina_mlp","cellina_gat","spatialprop")


def read(name):return json.loads((OUT/name).read_text())


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")


def main():
    ledger=read("compute_ledger.json")
    inventory=read("phase2_final_pod_inventory.json")
    assert ledger["pods"] and all(pod["status"]=="terminated" for pod in ledger["pods"])
    assert inventory["total_count"]==0 and inventory["pods"]==[],"Never score while a pod remains active"
    assert ledger.get("replacement_authorization",{}).get("consumed_at_utc"),"Replacement has not been launched"
    manifest_hash=hashlib.sha256((OUT/"primary_evaluation_loci.json").read_bytes()).hexdigest()
    assert manifest_hash==read("phase2_pre_pod_hygiene.json")["primary_evaluation_manifest_sha256_unchanged"]
    expected=[OUT/f"phase2_receiver_deltas/{model}_{fold}.h5" for fold in FOLDS for model in (*MODELS,"linear_cis_shift")]
    scoring_exit=None
    if all(path.is_file() for path in expected):
        result=subprocess.run([sys.executable,"src/t06_score_benchmark.py"],cwd=ROOT)
        scoring_exit=result.returncode
    result=subprocess.run([sys.executable,"verify_pipeline_contracts.py","--phase","2","--artifact_dir","./outputs"],
                          cwd=ROOT,capture_output=True,text=True,encoding="utf-8",errors="replace")
    save("phase2_contract_result.json",{"command":"python verify_pipeline_contracts.py --phase 2 --artifact_dir ./outputs",
         "exit_code":result.returncode,"stdout":result.stdout,"stderr":result.stderr,
         "recorded_at_utc":datetime.now(timezone.utc).isoformat()})
    training=[]
    diagnostic_rows=[]
    for fold in FOLDS:
        for model in MODELS:
            path=OUT/f"phase2_training/{model}_{fold}_audit.json"
            audit=json.loads(path.read_text()) if path.is_file() else None
            if audit:training.append(audit)
            metrics=audit.get("validation",{}) if audit else {}
            probe=(audit.get("probe") or {}) if audit else {}
            checkpoint=OUT/f"phase2_checkpoints/{model}_{fold}.pt"
            diagnostic_rows.append({"model":model,"heldout_mouse":fold,"status":audit["status"] if audit else "not_run",
                "val_recon_pearson":metrics.get("val_recon_pearson"),
                "val_mean_cell_lognorm_pearson":metrics.get("val_mean_cell_lognorm_pearson"),
                "z_probe_balanced_accuracy":probe.get("z_balanced_accuracy"),
                "zs_probe_balanced_accuracy":probe.get("zs_balanced_accuracy"),
                "relative_zone_accuracy_drop":probe.get("relative_zone_accuracy_drop"),
                "zone_probe_is_gating":False,"zone_probe_drop_ge_40pct":zone_diagnostic_flag(probe),
                "required_reconstruction_r":0.85,
                "epochs_run":audit.get("epochs_run") if audit else None,
                "best_epoch":audit.get("best_epoch") if audit else None,
                "checkpoint_present":checkpoint.is_file()})
    with (OUT/"phase2_t05_diagnostics.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(diagnostic_rows[0]));writer.writeheader();writer.writerows(diagnostic_rows)
    passed_count=sum(audit["status"]=="passed" for audit in training)
    quality_failures=[audit for audit in training if audit["status"]=="failed_quality_gate"]
    t05_passed=len(training)==9 and all(audit["status"]=="passed" for audit in training)
    passed=result.returncode==0 and scoring_exit==0 and t05_passed
    failure_path=OUT/"phase2_controller_failure.json"
    failure=json.loads(failure_path.read_text()) if failure_path.exists() else None
    if failure and failure["at_utc"]<ledger["pods"][-1]["billing_start_conservative_utc"]:failure=None
    source_paths=sorted([*ROOT.glob("src/*.py"),*ROOT.glob("scripts/*.py"),*ROOT.glob("scripts/*.sh"),ROOT/"verify_pipeline_contracts.py"])
    run_status="passed" if passed else "halted_T05_quality_gate" if quality_failures else "incomplete"
    summary={"status":run_status,"recorded_at_utc":datetime.now(timezone.utc).isoformat(),
        "primary_evaluation_manifest_sha256_unchanged":manifest_hash,"phase2_contract_exit_code":result.returncode,
        "scoring_exit_code":scoring_exit,"training_audits":training,"training_jobs_completed":len(training),
        "training_jobs_passed":passed_count,"training_jobs_failed_quality_gate":len(quality_failures),
        "training_jobs_not_run":9-len(training),"training_diagnostic_table":"outputs/phase2_t05_diagnostics.csv",
        "prediction_files_present":sum(path.is_file() for path in expected),"prediction_files_expected":len(expected),
        "active_pods_after_teardown":0,"cumulative_conservative_cost_usd":ledger["cumulative_gpu_cost_usd"],
        "provider_wallet_billed_usd":sum(pod.get("provider_wallet_billed_usd",0) for pod in ledger["pods"]),
        "current_controller_failure":failure,"phase3_started":any(pod.get("gpu_phase3_started",False) for pod in ledger["pods"]),
        "source_sha256":{path.relative_to(ROOT).as_posix():hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}}
    save("phase2_execution_summary.json",summary)
    save("phase2_active_controller.json",{"status":"completed" if passed else "stopped_T05_quality_gate" if quality_failures else "stopped_incomplete",
         "active_pods":0,"last_pod_id":ledger["pods"][-1]["pod_id"]})
    status=read("pipeline_status.json")
    status.pop("active_pod_id",None)
    status.update({"status":"phase2_passed" if passed else "phase2_halted_T05_quality_gate" if quality_failures else "phase2_incomplete_pod_terminated",
                   "phase2_contract_exit_code":result.returncode,"gpu_cost_usd":ledger["cumulative_gpu_cost_usd"],
                   "active_gpu_pods":0,"gpu_gate":"no_additional_pod_authorization",
                   "phase2_execution_summary":"outputs/phase2_execution_summary.json"})
    status["tasks"].update({"T04":"passed" if passed else "baseline_fits_complete_scoring_pending",
                            "T05":"passed" if t05_passed else "failed_quality_gate" if quality_failures else "incomplete",
                            "T06":"passed" if passed else "incomplete"})
    save("pipeline_status.json",status)
    print(result.stdout,flush=True)
    if result.returncode:print(result.stderr,flush=True)
    print(json.dumps({key:summary[key] for key in ["status","training_jobs_completed","prediction_files_present",
          "active_pods_after_teardown","cumulative_conservative_cost_usd","provider_wallet_billed_usd"]}),flush=True)
    if not passed:raise SystemExit(1)


if __name__=="__main__":main()
