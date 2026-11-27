"""Summarize observed mechanisms without treating hypotheses as guaranteed results."""
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd
from src.phase2_runtime import save_json
from src.phase3_contracts import assert_phase3_artifacts


def main():
    out=Path("outputs");assert_phase3_artifacts(out)
    manifest=json.loads((out/"primary_evaluation_loci.json").read_text())
    oracle=pd.read_csv(out/"phase3_oracle_cis_results.csv")
    primary=oracle[(oracle.evaluation_scope=="primary_high")&(oracle.intervention=="oracle_full")&
                   oracle.model.isin(["cellina_mlp","cellina_gat","spatialprop_raw"])]
    spectral=json.loads((out/"phase3_t08_audit.json").read_text())
    jac=[json.loads((out/f"phase3_jacobian/{model}_audit.json").read_text()) for model in ["cellina_mlp","cellina_gat","spatialprop"]]
    summary={"status":"completed","primary_evaluation_loci":manifest["high_loci"],"supplementary_loci":manifest["all_loci"],
        "extra_diagnostic_locus":"Lrrk2","heldout_mouse":"GSM9659883",
        "oracle_cis_gain_pct_ceiling":float(primary.gain_pct_ceiling.mean()),
        "macro_rff_energy_fraction":spectral["macro_rff_energy_fraction"],
        "intracellular_jacobian_mass_fraction":sum(row["strict_intracellular_mass_fraction"] for row in jac)/len(jac),
        "non_lr_jacobian_mass_fraction":sum(row["non_lr_mass_fraction"] for row in jac)/len(jac),
        "oracle_by_model":primary.groupby("model").gain_pct_ceiling.mean().to_dict(),
        "spectral_diagnostics":spectral,"jacobian_diagnostics":jac,
        "oracle_gain_units":"percentage points of approved full-cohort correlation ceiling: 100*(eta_oracle - eta_naive)",
        "hypotheses":{"oracle_gain_positive":bool(primary.gain_pct_ceiling.mean()>0),
                      "macro_energy_above_70pct":spectral["macro_rff_energy_fraction"]>0.7,
                      "non_lr_mass_above_80pct":sum(row["non_lr_mass_fraction"] for row in jac)/len(jac)>0.8},
        "primary_evaluation_manifest_sha256":hashlib.sha256((out/"primary_evaluation_loci.json").read_bytes()).hexdigest(),
        "artifact_tables":{"oracle":"outputs/phase3_oracle_cis_results.csv","spectral":"outputs/phase3_spectral_collapse.csv",
                           "jacobian_directory":"outputs/phase3_jacobian"},"phase4_started":False}
    save_json("outputs/phase3_diagnostics_summary.json",summary)
    print(json.dumps({key:summary[key] for key in ["oracle_cis_gain_pct_ceiling","macro_rff_energy_fraction","intracellular_jacobian_mass_fraction","hypotheses"]}),flush=True)


if __name__=="__main__":main()
