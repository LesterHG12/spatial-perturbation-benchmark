"""Seal passed Phase 2 inputs and pool cached naive predictions for Phase 3."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="4"
import json,sys,hashlib
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import anndata as ad,h5py,numpy as np,pandas as pd
from src.ceiling_data import PoolData
from src.trans_pools import RECEIVER_POOLS
from src.phase3_naive_cache import pooled_log2fc
from src.phase2_resume import sha,verify_all


def main():
    out=ROOT/"outputs"
    contract=json.loads((out/"phase2_contract_result.json").read_text())
    assert contract["exit_code"]==0
    manifest=json.loads((out/"phase2_resume_manifest.json").read_text())
    assert len(manifest["jobs"])==9,"Refresh the retained checkpoint manifest first"
    primary={**manifest,"jobs":[row for row in manifest["jobs"] if row["heldout"]=="GSM9659883"]}
    assert len(primary["jobs"])==3
    (out/"phase3_primary_checkpoints.json").write_text(json.dumps(primary,indent=2)+"\n")
    verify_all(ROOT,"phase3_primary_checkpoints.json")
    cache=out/"phase3_naive_mouse2_reference.h5";temporary=cache.with_suffix(".h5.tmp")
    with h5py.File(out/"phase1_center_trans_profiles.h5","r") as source,h5py.File(temporary,"w") as target:
        genes=ad.io.read_elem(source["genes"]).astype(str);loci=ad.io.read_elem(source["loci"]).astype(str)
        ad.io.write_elem(target,"genes",genes);ad.io.write_elem(target,"loci",loci)
        target.attrs["method"]="precision-weighted pooled log2FC of the original GPU-produced hard-zero deltas"
        target.attrs["heldout_mouse"]="GSM9659883"
        all_centers=source["All/centers"][:]
        for pool_id,pool in enumerate(RECEIVER_POOLS):
            full=PoolData(source,pool,loci);keep=full.mouse=="GSM9659883"
            controls=full.control[keep].toarray().astype(np.float32);weights=full.weights[keep];labels=full.locus[keep]
            positions=pd.Index(all_centers).get_indexer(full.centers[keep])
            for model in ["cellina_mlp","cellina_gat","spatialprop_raw","spatialprop_tempered"]:
                parent="spatialprop" if model.startswith("spatialprop") else model
                with h5py.File(out/f"phase2_receiver_deltas/{parent}_GSM9659883.h5","r") as prediction:
                    value=pooled_log2fc(prediction,model,"hard_zero",pool_id,positions,controls,weights,labels,len(loci))
                assert value.shape==(18,28990) and np.isfinite(value).all()
                target.create_dataset(f"{pool}/{model}",data=value,compression="lzf")
            print(f"Cached original naive comparisons: {pool}",flush=True)
    temporary.replace(cache)
    files=["outputs/phase2_contract_result.json","outputs/phase2_zero_shot_metrics.csv",
        "outputs/phase2_benchmark_summary.csv","outputs/phase3_primary_checkpoints.json",
        "outputs/phase3_naive_mouse2_reference.h5","outputs/primary_evaluation_loci.json",
        "outputs/phase2_split_audit.json","outputs/phase2_input_audit.json","outputs/phase3_input_audit.json",
        "outputs/phase1_center_trans_profiles.h5","outputs/phase1_split_half_ceiling.csv",
        "outputs/t03_discovery_gene_panels.csv","data/processed/phase2_input.h5","data/processed/phase3_input.h5",
        "data/processed/phase2_graphs/evaluation.npz","data/processed/phase2_graphs/GSM9659883_val.npz",
        "outputs/phase2_baselines/GSM9659883.npz"]
    for job in primary["jobs"]:
        files.extend([job["checkpoint"],job["audit"]])
        files.append(f"outputs/phase3_spectral_raw/{job['model']}_GSM9659883.csv")
    sealed={name:sha(ROOT/name) for name in files}
    provenance={f"outputs/phase2_receiver_deltas/{model}_GSM9659883.h5":sha(out/f"phase2_receiver_deltas/{model}_GSM9659883.h5")
        for model in ["cellina_mlp","cellina_gat","spatialprop"]}
    seal={"created_at_utc":datetime.now(timezone.utc).isoformat(),"phase2_contract_exit_code":0,
        "files":sealed,"original_naive_prediction_sources":provenance,"all_nine_checkpoints_retained_locally":True,
        "policy":"Phase 3-only resumption. Original GPU predictions are pooled on CPU without inference; models, truth, frozen panels and control splits are unchanged."}
    (out/"phase3_resume_seal.json").write_text(json.dumps(seal,indent=2)+"\n")
    print(f"Sealed {len(files)} Phase 3 input artifacts; cached naive reference {cache.stat().st_size/2**20:.1f} MiB.",flush=True)


if __name__=="__main__":main()
