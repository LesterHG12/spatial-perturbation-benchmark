"""Local Phase 3 verification/reporting after confirmed teardown; no GPU actions."""
from datetime import datetime,timezone
import json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];out=ROOT/"outputs"


def main():
    ledger=json.loads((out/"compute_ledger.json").read_text());inventory=json.loads((out/"phase2_final_pod_inventory.json").read_text())
    assert all(p["status"]=="terminated" for p in ledger["pods"]) and inventory["total_count"]==0
    result=subprocess.run([sys.executable,"verify_pipeline_contracts.py","--phase","3","--artifact_dir","./outputs"],
        cwd=ROOT,capture_output=True,text=True,encoding="utf-8",errors="replace")
    report={"command":"python verify_pipeline_contracts.py --phase 3 --artifact_dir ./outputs","exit_code":result.returncode,
            "stdout":result.stdout,"stderr":result.stderr,"recorded_at_utc":datetime.now(timezone.utc).isoformat()}
    (out/"phase3_contract_result.json").write_text(json.dumps(report,indent=2)+"\n")
    phase2=json.loads((out/"phase2_contract_result.json").read_text());passed=phase2["exit_code"]==0 and result.returncode==0
    status=json.loads((out/"pipeline_status.json").read_text());status.update({"phase3_contract_exit_code":result.returncode,
        "status":"phase3_passed" if passed else "combined_phase2_phase3_stopped_after_teardown","phase4_started":False,"active_gpu_pods":0,
        "gpu_cost_usd":ledger["cumulative_gpu_cost_usd"]})
    for task in ["T07","T08","T09"]:status["tasks"][task]="passed" if result.returncode==0 else "completed_unverified" if (out/"phase3_diagnostics_summary.json").exists() else "incomplete"
    (out/"pipeline_status.json").write_text(json.dumps(status,indent=2)+"\n")
    (out/"phase2_active_controller.json").write_text(json.dumps({"status":"completed" if passed else "stopped_incomplete",
        "active_pods":0,"last_pod_id":ledger["pods"][-1]["pod_id"],"phase2_contract_exit_code":phase2["exit_code"],"phase3_contract_exit_code":result.returncode},indent=2)+"\n")
    print(result.stdout,flush=True)
    if result.stderr:print(result.stderr,flush=True)
    print(json.dumps({"both_phases_passed":passed,"active_pods":0,"conservative_spend_usd":ledger["cumulative_gpu_cost_usd"],
                      "wallet_billed_usd":ledger["cumulative_provider_billed_usd"]}),flush=True)
    if not passed:raise SystemExit(1)


if __name__=="__main__":main()
