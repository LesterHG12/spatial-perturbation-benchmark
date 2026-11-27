"""Plot observed Phase 2 scores without forcing the preregistered hypothesis."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


root=Path(__file__).resolve().parents[1];out=root/"outputs"
assert json.loads((out/"phase2_contract_result.json").read_text())["exit_code"]==0
table=pd.read_csv(out/"phase2_benchmark_summary.csv")
models=["global_mean","receiver_type_mean","systema_pan_centroid","linear_ncem","linear_cis_shift",
        "vanilla_cellina","vanilla_cellina_gat","vanilla_spatialprop_raw","vanilla_spatialprop_tempered"]
labels=["Global mean","Receiver mean","Pan-guide centroid*","Linear NCEM","Linear cis shift",
        "Cellina MLP","Cellina GATv2","SpatialProp raw","SpatialProp tempered"]
methods=[("hard_zero","Hard zero","#0072B2"),("quantile_01","1st percentile","#E69F00"),("type_swap","Type swap","#009E73")]
plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(1,2,figsize=(6.75,4.6),sharey=True,layout="constrained")
for axis,metric,title in zip(axes,["de_weighted_spearman","ceiling_normalized_score"],
                            ["DE-weighted Spearman","Ceiling-normalized score"]):
    for i,(method,label,color) in enumerate(methods):
        local=table[table.intervention==method].set_index("model").loc[models,metric]
        axis.barh(np.arange(len(models))+(i-1)*0.25,local,height=0.24,color=color,label=label)
    axis.axvline(0,color="black",linewidth=0.6)
    axis.set_yticks(np.arange(len(models)),labels,fontsize=8)
    axis.set_xlabel(title)
    axis.grid(axis="x",alpha=0.18);axis.set_axisbelow(True)
axes[0].invert_yaxis()
axes[0].legend(frameon=False,fontsize=8,loc="lower left",bbox_to_anchor=(0,1.01))
fig.suptitle("Phase 2: zero-shot benchmark (12 frozen primary loci)",fontsize=10)
fig.supxlabel("Equal locus means on approved receiver pools; signed scores are not clipped. *Test-derived diagnostic null.",fontsize=8)
fig.savefig(out/"fig1b_phase2_benchmark.pdf",bbox_inches="tight")
fig.savefig(out/"fig1b_phase2_benchmark.png",dpi=300,bbox_inches="tight")
print("Saved observed Phase 2 benchmark figure (PDF/PNG).")
