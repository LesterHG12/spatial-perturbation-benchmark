"""Publication-size panels from measured diagnostic tables, including negative results."""
import json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];out=ROOT/"outputs"
summary=json.loads((out/"phase3_diagnostics_summary.json").read_text())
oracle=pd.read_csv(out/"phase3_oracle_summary.csv")
spectral=pd.read_csv(out/"phase3_spectral_collapse.csv")
models=["cellina_mlp","cellina_gat","spatialprop_raw"];labels=["MLP","GATv2","GIN"]
plt.rcParams.update({"font.size":8,"pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(1,3,figsize=(6.75,3.2),layout="constrained")
methods=[("oracle_full","Full","#0072B2"),("oracle_secretome_surfaceome","LR","#009E73"),("oracle_intracellular","Intracellular","#E69F00")]
for j,(method,label,color) in enumerate(methods):
    values=oracle[oracle.intervention==method].set_index("model").loc[models,"gain_pct_ceiling"]
    axes[0].bar(np.arange(3)+(j-1)*0.24,values,width=0.23,color=color,label=label)
axes[0].axhline(0,color="black",lw=0.6);axes[0].set_ylabel("Oracle − naive (ceiling pp)");axes[0].set_title("A  Oracle-Cis gain")
axes[0].legend(frameon=False,fontsize=8,loc="best")
macro=[];observed=[]
for model in models:
    rows=spectral[(spectral.model==model)&(spectral.intervention=="hard_zero")&(spectral.evaluation_scope=="primary_high")&~spectral.zero_shift]
    macro.append(rows.macro_energy_fraction.mean() if len(rows) else 0.)
    reference=spectral[(spectral.model=="observed_trans")&spectral.locus.isin(rows.locus)]
    observed.append(reference.macro_energy_fraction.mean() if len(reference) else 0.)
axes[1].bar(np.arange(3)-0.18,macro,width=0.35,label="Model",color="#0072B2")
axes[1].bar(np.arange(3)+0.18,observed,width=0.35,label="Observed",color="#999999")
axes[1].set_ylim(0,1);axes[1].set_ylabel("Macro RFF energy fraction");axes[1].set_title("B  Spatial spectrum")
axes[1].legend(frameon=False,fontsize=8)
jac=summary["jacobian_diagnostics"];by_model={r["model"]:r for r in jac};bottom=np.zeros(3)
for field,label,color in [("lr_union_mass_fraction","LIANA LR","#009E73"),("strict_intracellular_mass_fraction","Intracellular","#E69F00"),("other_or_unknown_mass_fraction","Other / unknown","#BBBBBB")]:
    values=np.array([by_model[m][field] for m in ["cellina_mlp","cellina_gat","spatialprop"]])
    axes[2].bar(np.arange(3),values,bottom=bottom,color=color,label=label);bottom+=values
axes[2].set_ylim(0,1);axes[2].set_ylabel("Squared Jacobian mass fraction");axes[2].set_title("C  Feature attribution")
axes[2].legend(frameon=True,facecolor="white",edgecolor="none",framealpha=1,fontsize=8,loc="lower left")
for axis in axes:
    axis.set_xticks(np.arange(3),labels);axis.grid(axis="y",alpha=0.15);axis.set_axisbelow(True)
fig.suptitle("Mechanistic diagnostics: held-out Mouse 2",fontsize=10)
fig.savefig(out/"fig2_phase3_diagnostics.pdf",bbox_inches="tight")
fig.savefig(out/"fig2_phase3_diagnostics.png",dpi=300,bbox_inches="tight")
print("Saved measured Phase 3 diagnostic panels (PDF/PNG).")
