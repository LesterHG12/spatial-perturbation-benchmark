"""Assemble the completed T10 evaluations with explicit coverage and provenance."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--ref-run-dir", type=Path, help="Extracted RefSpatialVAE Colab results")
args = parser.parse_args()
base = ROOT / "outputs/phase4_colab"
manifest = json.loads((ROOT / "outputs/primary_evaluation_loci.json").read_text())
loci = manifest["all_loci"]
models = ["cellina_mlp", "cellina_gat", "spatialprop_raw", "spatialprop_tempered"]
coverage = pd.read_csv(base / "t10_collectri_coverage.csv").set_index("locus")

sources = [
    ("tcis_obs", base / "pilot_spatial_results/t10_pilot_spatial_scores.csv",
     "directed observational pilot; other locus predictions retain hard-zero baseline"),
    ("tcis_scprior_unmasked", base / "scprior/scprior_spatial_scores.csv",
     "exploratory dissociated shift, unmasked; all 17 locus predictions replaced"),
    ("tcis_scprior_collectri", base / "scprior/collectri_verified/scprior_collectri_spatial_scores.csv",
     "exploratory dissociated shift, restricted directed panel; other predictions retain hard-zero baseline"),
]
tables = []
for method, path, centering in sources:
    table = pd.read_csv(path)
    assert not table.duplicated(["model", "locus"]).any()
    table["method"] = method
    table["status"] = "evaluated"
    table["systema_context"] = centering
    table["result_provenance"] = str(path.relative_to(ROOT))
    tables.append(table)

reference_complete = args.ref_run_dir is not None
if reference_complete:
    run = args.ref_run_dir.resolve()
    training = json.loads((run / "training_audit.json").read_text())
    evaluation = json.loads((run / "t10_reference_result.json").read_text())
    prediction = json.loads((run / "prediction_audit.json").read_text())
    assert (run / "refspatialvae_GSM9659883.pt").is_file()
    assert training["status"] == "passed" and training["validation"]["val_recon_pearson"] >= 0.85
    assert training["zone_probe_is_gating"] is False
    assert training["train_cells"] == 96300 and training["validation_cells"] == 77816
    assert training["train_targeting_cells"] == 0 and training["train_graph_nodes_all_clean"]
    assert evaluation["status"] == "completed" and evaluation["training_gate"]["val_reconstruction_passed"]
    assert evaluation["heldout_mouse"] == prediction["heldout_mouse"] == training["heldout_mouse"] == "GSM9659883"
    assert evaluation["checkpoint_epoch"] == prediction["checkpoint_epoch"] == training["best_epoch"]
    assert prediction["checkpoint_run_id"] == training["run_id"]
    assert prediction["all_17_targeting_loci_predicted"] and prediction["state_audit"]["sanity_gate_passed"]
    naive = pd.read_csv(run / "refspatialvae_hard_zero_scores.csv")
    path = run / "refspatialvae_t10_scores.csv"
    ref = pd.read_csv(path)
    assert set(naive.locus) == set(loci) and len(naive) == len(loci)
    assert len(ref) == 2 and set(ref.locus) == set(evaluation["scored_directed_loci"]) == {"Srf", "Olig2"}
    assert ref.model.eq("refspatialvae").all() and naive.model.eq("refspatialvae").all()
    matched = ref.merge(naive, on=["model", "locus", "heldout_mouse", "receiver_pool", "n_centers"], suffixes=("", "_naive"))
    assert len(matched) == 2
    np.testing.assert_allclose(matched.hard_zero_eta, matched.hard_zero_eta_naive)
    np.testing.assert_allclose(ref.eta_gain_percentage_points, 100 * (ref.tcis_eta - ref.hard_zero_eta))
    ref["method"] = "tcis_obs"
    ref["status"] = "evaluated"
    ref["systema_context"] = "directed observational pilot; other locus predictions retain hard-zero baseline"
    ref["result_provenance"] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    tables[0] = pd.concat([tables[0], ref], ignore_index=True)

missing = []
for (method, _, _), table in zip(sources, tables):
    observed = set(zip(table["model"], table["locus"]))
    for model in models + ["refspatialvae"]:
        for locus in loci:
            if (model, locus) in observed:
                continue
            if model == "refspatialvae" and not reference_complete:
                status = "unrun_no_checkpoint"
            elif method in {"tcis_obs", "tcis_scprior_collectri"} and coverage.loc[locus, "outgoing_modeled"] == 0:
                status = "non_estimable_no_directed_edge"
            else:
                status = "not_evaluated"
            missing.append({"method": method, "model": model, "locus": locus, "status": status})

result = pd.concat([*tables, pd.DataFrame(missing)], ignore_index=True)
assert len(result) == len(sources) * len(models + ["refspatialvae"]) * len(loci)
assert not result.duplicated(["method", "model", "locus"]).any()
assert np.isfinite(result.loc[result.status.eq("evaluated"), "eta_gain_percentage_points"]).all()
result["t10_gate_status"] = "completed_mouse2_directed_panel" if reference_complete else "incomplete_refspatialvae_unrun"
destination = ROOT / "results/ablation_step1_tcis.parquet"
destination.parent.mkdir(exist_ok=True)
result.to_parquet(destination, index=False)
print(result.groupby(["method", "status"]).size().to_string())
print("Saved", destination)
