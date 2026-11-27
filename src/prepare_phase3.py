"""Local CPU annotation/basis preparation; performs no model fitting/evaluation."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="4"
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import anndata as ad
import h5py,numpy as np,pandas as pd,rdata
from src.phase3_math import spectral_bases
from src.trans_pools import NEURONAL_TYPES,GLIAL_TYPES


def main():
    with h5py.File(ROOT/"data/processed/phase2_input.h5","r") as source:
        obs=ad.io.read_elem(source["obs"]);genes=ad.io.read_elem(source["genes_all"]).astype(str)
    with h5py.File(ROOT/"data/processed/hippo_curated.h5ad","r") as source:
        xy=ad.io.read_elem(source["obsm/spatial"])
        assert obs.index.equals(ad.io.read_elem(source["obs"]).index)
    lr=pd.read_parquet(ROOT/"data/processed/mouse_lr_consensus.parquet")
    ligand=set(g for item in lr.ligand for g in item.split("_"));receptor=set(g for item in lr.receptor for g in item.split("_"))
    info=rdata.read_rda(ROOT/"data/raw/priors/CellChatDB.mouse.rda")["CellChatDB.mouse"]["geneInfo"]
    location=(info["Location"].fillna("")+";"+info["Keywords"].fillna("")).astype(str)
    outside=location.str.contains("Secreted|Extracellular|Cell membrane|Cell surface|Plasma membrane|Transmembrane",case=False)
    inside=location.str.contains("Cytoplasm|Cytosol|Nucleus|Mitochondri|Ribosom|Endoplasmic|Golgi|Lysosom|Peroxisom|Proteasom",case=False)
    strict=set(info.loc[inside&~outside,"Symbol"])-set(info.loc[outside,"Symbol"])-ligand-receptor
    manifest=json.loads((ROOT/"outputs/primary_evaluation_loci.json").read_text())
    approved={row["locus"]:row["receiver_pool"] for row in manifest["primary_evaluation"]}
    pack=np.load(ROOT/"data/processed/phase2_graphs/evaluation.npz")
    centers,case,receivers,labels=(pack[key] for key in ["centers","case_index","roots","center_labels"])
    center_mice=obs.mouse_id.astype(str).to_numpy()[centers]
    receiver_types=obs.cell_type.astype(str).to_numpy()[receivers]
    with h5py.File(ROOT/"outputs/phase1_center_trans_profiles.h5","r") as source:
        allowed_centers={pool:source[pool+"/centers"][:] for pool in ["All","Neuronal","Glial"]}
    region=obs.anatomical_region.astype(str).to_numpy()
    output=ROOT/"data/processed/phase3_input.h5";group_audits=[]
    with h5py.File(output,"w") as handle:
        handle.create_dataset("xy_um",data=xy)
        ad.io.write_elem(handle,"genes",genes)
        for name,members in [("ligand_mask",ligand),("receptor_mask",receptor),("lr_mask",ligand|receptor),("strict_intracellular_mask",strict)]:
            handle.create_dataset(name,data=np.isin(genes,list(members)))
        ad.io.write_elem(handle,"lr_pairs",lr)
        for locus in manifest["all_loci"]:
            pool=approved.get(locus,"All")
            keep=(center_mice[case]=="GSM9659883")&(labels[case].astype(str)==locus)
            keep&=np.isin(centers[case],allowed_centers[pool])
            if pool=="Neuronal":keep&=np.isin(receiver_types,list(NEURONAL_TYPES))
            if pool=="Glial":keep&=np.isin(receiver_types,list(GLIAL_TYPES))
            rows=np.flatnonzero(keep);assert len(rows)>0,f"No held-out Mouse 2 receivers for {locus}/{pool}"
            q,categorical,ranges=spectral_bases(xy[receivers[rows]],region[receivers[rows]])
            group=handle.create_group("spectral/"+locus)
            group.create_dataset("rows",data=rows);group.create_dataset("q",data=q)
            group.create_dataset("region_q",data=categorical)
            group.attrs["ranges"]=json.dumps(ranges);group.attrs["receiver_pool"]=pool
            group_audits.append({"locus":locus,"receiver_pool":pool,"n_receiver_instances":len(rows),"rank":q.shape[1],"region_rank":categorical.shape[1]})
    audit={"status":"prepared","heldout_mouse":"GSM9659883","spectral_groups":group_audits,
        "basis":"paired sine/cosine RFFs: eight frequencies per band plus macro intercept; cycles per micrometre; successive orthogonal projections macro, meso, micro",
        "basis_seed":42,"coordinates_used_for_model_training":False,"strict_intracellular_annotation":"CellChat UniProt intracellular location and no extracellular/surface/transmembrane annotation; unknown/non-LIANA extracellular genes kept separate",
        "oracle_profile_policy":"within-held-out-mouse, locus/subtype means over the verified single-target matched centers; empirical RNA used only by explicitly labeled oracle diagnostics",
        "primary_evaluation_manifest_sha256":hashlib.sha256((ROOT/"outputs/primary_evaluation_loci.json").read_bytes()).hexdigest(),
        "output":str(output.relative_to(ROOT)),"output_bytes":output.stat().st_size}
    (ROOT/"outputs/phase3_input_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit),flush=True)


if __name__=="__main__":main()
