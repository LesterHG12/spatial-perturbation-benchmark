"""Record actual GPU-stage completion before the in-pod scientific phase gate."""
import csv,json
from pathlib import Path
from src.t05_quality import assert_training_sanity,zone_diagnostic_flag


def main():
    out=Path("outputs");rows=[]
    for heldout in ["GSM9659883","GSM8449354","GSM9659884"]:
        for model in ["cellina_mlp","cellina_gat","spatialprop"]:
            audit=json.loads((out/f"phase2_training/{model}_{heldout}_audit.json").read_text());assert_training_sanity(audit)
            probe=audit.get("probe") or {}
            rows.append({"model":model,"heldout_mouse":heldout,"status":audit["status"],
                "val_recon_pearson":audit["validation"]["val_recon_pearson"],
                "val_mean_cell_lognorm_pearson":audit["validation"]["val_mean_cell_lognorm_pearson"],
                "relative_zone_accuracy_drop":probe.get("relative_zone_accuracy_drop"),"zone_probe_is_gating":False,
                "zone_probe_drop_ge_40pct":zone_diagnostic_flag(probe),
                "required_reconstruction_r":0.85})
        for model in ["cellina_mlp","cellina_gat","spatialprop","linear_cis_shift"]:
            assert (out/f"phase2_receiver_deltas/{model}_{heldout}.h5").is_file()
            assert (out/f"phase2_training/{model}_{heldout}_prediction_audit.json").is_file()
    with (out/"phase2_t05_diagnostics.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/"phase2_gpu_stage_completion.json").write_text(json.dumps({"training_complete":True,"predictions_complete":True,
        "n_model_fold_checkpoints":9,"n_prediction_files":12,"pod_teardown_deferred_until":"authorized Phase 3 completes or any error"},indent=2)+"\n")
    print("All nine reconstruction-gated fits and twelve prediction files present.",flush=True)


if __name__=="__main__":main()
