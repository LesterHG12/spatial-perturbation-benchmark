"""Converge the existing T03 ASH likelihood; preserve the computed split/bootstrap statistics."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONHASHSEED"] = "42"
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import shutil
import numpy as np
import pandas as pd
from src.reliability import ash_normal_mixture,spearman_brown
from src.t03_split_half_ceiling import plot_results


def main():
    history=Path("outputs/history/t03_before_ash_simplex_polish")
    history.mkdir(parents=True,exist_ok=True)
    for name in ["phase1_split_half_ceiling.csv","t03_ceiling_audit.json"]:
        if not (history/name).exists():
            shutil.copy2(Path("outputs")/name,history/name)
    table=pd.read_csv("outputs/phase1_split_half_ceiling.csv")
    assert "rho_full" not in table, "Legacy ASH gate polish is disabled for calibrated v2 results; run T03 instead"
    immutable_columns=table.drop(columns=["ash_r12","r_ceil_half","r_ceil_full","ash_reliability_tier","tier"])
    posterior,fit=ash_normal_mixture(table.fisher_z_observed,table.fisher_z_bootstrap_se)
    assert fit["simplex_polish"]["success"]
    table["ash_r12"]=np.tanh(posterior)
    table["r_ceil_half"],table["r_ceil_full"]=spearman_brown(table.ash_r12)
    table["ash_reliability_tier"]=np.where(table.ash_r12>=0.25,"high","noise_limited")
    table["tier"]=np.where(table.ash_r12>=0.25,"High-Reproducibility","Noise-Limited")
    pd.testing.assert_frame_equal(immutable_columns,table[immutable_columns.columns])
    table.to_csv("outputs/phase1_split_half_ceiling.csv",index=False)
    table.to_parquet("data/processed/ceiling_metrics.parquet",index=False)
    report=json.loads(Path("outputs/t03_ceiling_audit.json").read_text())
    high=int((table.ash_reliability_tier=="high").sum())
    report.update({"ASH":fit,"n_high_reproducibility_loci":high,"status":"passed" if high>=3 else "failed_reproducibility_gate",
                   "numerical_refinement":"Converged simplex likelihood polish after slow dense-grid EM; raw correlations, standard errors and all 50 block-bootstrap resamples unchanged"})
    for path in ["outputs/t03_ceiling_audit.json","logs/t03_ceiling_audit.json"]:
        Path(path).write_text(json.dumps(report,indent=2)+"\n")
    plot_results(table)
    print(table[["locus","spearman_de_weighted","ash_r12","r_ceil_full","ash_reliability_tier"]].to_string(index=False))
    print("Converged ASH fit; high-reproducibility count:",high)


if __name__=="__main__":
    main()
