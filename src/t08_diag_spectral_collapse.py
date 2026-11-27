"""GPU empirical projection matched to captured full-gene model-shift spectra."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import anndata as ad,h5py,numpy as np,pandas as pd,torch
from src.phase2_runtime import FrozenData,deadline_check,save_json
from src.phase3_runtime import SpectralAccumulator


def main():
    data=FrozenData("GSM9659883",training=False)
    saved=np.load("data/processed/phase2_graphs/evaluation.npz")
    centers,case,receivers=(saved[key] for key in ["centers","case_index","roots"])
    rows=np.flatnonzero(data.obs.mouse_id.astype(str).to_numpy()[centers[case]]==data.heldout)
    with h5py.File("data/processed/phase2_input.h5","r") as source:counts=ad.io.read_elem(source["counts_all"])
    # Pool-specific controls are matched to the same center and verified lineage.
    baselines={}
    with h5py.File("outputs/phase1_center_trans_profiles.h5","r") as source:
        for pool in ["All","Neuronal","Glial"]:
            ids=pd.Index(source[pool+"/centers"][:]).get_indexer(centers)
            controls=ad.io.read_elem(source[pool+"/control_linear"]).toarray()
            matrix=np.zeros((len(centers),len(data.genes)),np.float32)
            matrix[ids>=0]=controls[ids[ids>=0]]
            baselines[pool]=torch.as_tensor(matrix,device=data.device)
    accumulator=SpectralAccumulator(len(receivers),len(data.genes))
    for start in range(0,len(rows),256):
        deadline_check();chosen=rows[start:start+256];rid=receivers[chosen]
        target=torch.as_tensor(counts[rid].toarray(),device=data.device,dtype=torch.float32)
        observed=target/data.library[torch.as_tensor(rid,device=data.device),None]*10000
        for locus,group in accumulator.groups.items():
            selected=np.flatnonzero(group["lookup"][chosen]>=0)
            if not len(selected):continue
            selected_rows=chosen[selected];cid=torch.as_tensor(case[selected_rows],device=data.device)
            delta=observed[torch.as_tensor(selected,device=data.device)]-baselines[group["pool"]][cid]
            # Each chosen row belongs to exactly one locus; add() filters pools.
            accumulator.add("observed_trans","observed",selected_rows,delta)
    accumulator.finish("outputs/phase3_spectral_raw/observed_GSM9659883.csv")
    tables=[pd.read_csv(f"outputs/phase3_spectral_raw/{model}_GSM9659883.csv") for model in ["cellina_mlp","cellina_gat","spatialprop","observed"]]
    table=pd.concat(tables,ignore_index=True)
    manifest=json.loads(Path("outputs/primary_evaluation_loci.json").read_text())
    table["evaluation_scope"]=np.where(table.locus.isin(manifest["high_loci"]),"primary_high","supplementary_only")
    table.to_csv("outputs/phase3_spectral_collapse.csv",index=False)
    main=table[(table.evaluation_scope=="primary_high")&(table.intervention=="hard_zero")&table.model.isin(["cellina_mlp","cellina_gat","spatialprop_raw"])]
    nonzero=main[~main.zero_shift];measured=table[(table.model=="observed_trans")&(table.evaluation_scope=="primary_high")]
    audit={"task":"T08","status":"completed","heldout_mouse":data.heldout,"n_output_genes":len(data.genes),
        "macro_rff_energy_fraction":float(nonzero.macro_energy_fraction.mean()) if len(nonzero) else 0.,
        "observed_macro_rff_energy_fraction":float(measured.macro_energy_fraction.mean()),
        "anatomical_region_r2":float(nonzero.anatomical_region_r2.mean()) if len(nonzero) else 0.,
        "n_primary_model_locus_rows":len(main),"n_zero_shift_rows":int(main.zero_shift.sum()),
        "all_zero_shift_policy":"zero ratio is explicitly flagged; excluded from nonzero-pattern means",
        "full_gene_projections_on_cuda":True,"model_training_used_coordinates":False,
        "frequency_units":"cycles per micrometre, phase=2*pi*f dot centered raw within-section coordinates",
        "bands":{"macro":[0,0.004],"meso":[0.004,0.02],"micro":[0.02,0.1]},
        "projection_order":"mutually orthogonal macro then residual meso then residual micro; remainder reported",
        "observation_unit":"verified center-receiver instance; repeated receiver cells are descriptive contexts, not independent biological replicates",
        "comparison_limit":"Observed receiver-level shifts include capture noise; report raw and mean-centered energy and matched anatomical-region regressions"}
    save_json("outputs/phase3_t08_audit.json",audit);print(json.dumps(audit),flush=True)


if __name__=="__main__":main()
