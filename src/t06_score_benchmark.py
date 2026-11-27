"""Local CPU scoring after GPU teardown, with frozen Phase 1 panels/normalizers."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="4"
os.environ["OMP_NUM_THREADS"]="4"
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import hashlib
import json
import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import stats
from src.ceiling_data import PoolData
from src.cis_qc import bh_adjust
from src.reliability import spearman,weighted_correlation
from src.trans_pools import systema,RECEIVER_POOLS


METHODS=("hard_zero","quantile_01","type_swap")
MODELS={"cellina_mlp":"vanilla_cellina","cellina_gat":"vanilla_cellina_gat",
        "spatialprop_raw":"vanilla_spatialprop_raw","spatialprop_tempered":"vanilla_spatialprop_tempered",
        "linear_cis_shift":"linear_cis_shift"}
NULL_MODELS=("global_mean","receiver_type_mean","systema_pan_centroid","linear_ncem")


def score_correlation(truth,prediction,weights=None):
    if np.ptp(prediction)<1e-12:return 0.,True
    value=spearman(truth,prediction,weights)
    return (float(value),False) if np.isfinite(value) else (0.,True)


def main():
    manifest_path=Path("outputs/primary_evaluation_loci.json")
    manifest_bytes=manifest_path.read_bytes();manifest=json.loads(manifest_bytes)
    approved={row["locus"]:row for row in manifest["primary_evaluation"]}
    ceiling=pd.read_csv("outputs/phase1_split_half_ceiling.csv").set_index("locus")
    panels=pd.read_csv("outputs/t03_discovery_gene_panels.csv")
    metadata=json.loads(Path("outputs/phase2_input_audit.json").read_text())
    assert hashlib.sha256(manifest_bytes).hexdigest()==metadata["primary_evaluation_manifest_sha256"]
    prediction_dir=Path("outputs/phase2_receiver_deltas")
    output=Path("outputs/phase2_counterfactual_signatures.h5")
    pool_truth,pool_significance,pool_panels,predictions,pool_counts={}, {}, {}, {}, {}
    with h5py.File("outputs/phase1_center_trans_profiles.h5","r") as source,h5py.File(output,"w") as signatures:
        genes=ad.io.read_elem(source["genes"]).astype(str);loci=ad.io.read_elem(source["loci"]).astype(str)
        targets,ntc=np.flatnonzero(loci!="safe_harbour_ntc"),list(loci).index("safe_harbour_ntc")
        ad.io.write_elem(signatures,"genes",genes);ad.io.write_elem(signatures,"loci",loci)
        all_centers=source["All/centers"][:]
        for pool_id,pool in enumerate(RECEIVER_POOLS):
            data=PoolData(source,pool,loci)
            raw,_,_=data.aggregate(np.arange(len(data.group_names)))
            truth=systema(raw,targets,ntc)
            pool_truth[pool]=(raw,truth)
            pool_counts[pool]={str(loci[g]):int((data.locus==g).sum()) for g in targets}
            pool_significance[pool]={};pool_panels[pool]={}
            for partition_id,frame in panels[panels.receiver_pool==pool].groupby("partition_id"):
                discovery=frame.discovery_groups.iloc[0].split(";")
                ids=pd.Index(data.group_names).get_indexer(discovery)
                assert (ids>=0).all()
                observed,n,_,variance,neff=data.aggregate(ids,True)
                centered=systema(observed,targets,ntc)
                residual_variance=variance+variance[targets].sum(axis=0)/len(targets)**2
                residual_variance[targets]-=2*variance[targets]/len(targets)
                scores=centered/np.sqrt(np.maximum(residual_variance,1e-16))
                for _,row in frame.iterrows():
                    g=list(loci).index(row.locus)
                    p=2*stats.t.sf(np.abs(scores[g]),max(neff[g]-1,1));p[~np.isfinite(p)]=1
                    pool_significance[pool][(int(partition_id),row.locus)]=bh_adjust(p)<0.05
                    indices=pd.Index(genes).get_indexer(row.genes.split(";"))
                    assert (indices>=0).all()
                    pool_panels[pool][(int(partition_id),row.locus)]=(indices,np.asarray(json.loads(row.gene_weights)))
            control=ad.io.read_elem(source[f"{pool}/control_linear"])
            precision=source[f"{pool}/precision"][:]
            pool_positions=pd.Index(all_centers).get_indexer(data.centers)
            assert (pool_positions>=0).all()
            for internal,model_name in MODELS.items():
                parent="spatialprop" if internal.startswith("spatialprop") else internal
                for method in METHODS:
                    case=control.toarray().astype(np.float32)
                    seen=np.zeros(len(data.centers),bool)
                    for heldout in ["GSM8449354","GSM9659883","GSM9659884"]:
                        with h5py.File(prediction_dir/f"{parent}_{heldout}.h5","r") as prediction:
                            global_ids=prediction["global_case_indices"][:]
                            local=pd.Index(global_ids).get_indexer(pool_positions)
                            keep=local>=0
                            assert not seen[keep].any();seen[keep]=True
                            # HDF5 row indices are sorted because all T02 pools
                            # retain the canonical global center order.
                            case[keep]+=prediction[f"{internal}/{method}"][pool_id,local[keep],:]
                    assert seen.all(),"Missing out-of-animal center predictions"
                    np.maximum(case,0,out=case)
                    effect=[]
                    for g in range(len(loci)):
                        mask=data.locus==g
                        a=np.average(case[mask],axis=0,weights=precision[mask])
                        b=np.asarray(control[mask].T@precision[mask]).ravel()/precision[mask].sum()
                        effect.append(np.log2((a+1e-6)/(b+1e-6)))
                    raw_pred=np.vstack(effect);centered_pred=systema(raw_pred,targets,ntc)
                    predictions[(model_name,method,pool)]=(raw_pred,centered_pred)
                    group=signatures.require_group(f"{model_name}/{method}/{pool}")
                    group.create_dataset("log2fc_raw",data=raw_pred.astype(np.float32),compression="lzf")
                    group.create_dataset("log2fc_systema",data=centered_pred.astype(np.float32),compression="lzf")
            for model_name in NULL_MODELS:
                for method in METHODS:
                    raw_pred=np.zeros_like(raw)
                    if model_name=="systema_pan_centroid":raw_pred[targets]=raw[targets].mean(axis=0)
                    centered_pred=np.zeros_like(raw) # exact null, avoid rounding of a repeated centroid
                    predictions[(model_name,method,pool)]=(raw_pred,centered_pred)
                    group=signatures.require_group(f"{model_name}/{method}/{pool}")
                    group.create_dataset("log2fc_raw",data=raw_pred.astype(np.float32),compression="lzf")
                    group.create_dataset("log2fc_systema",data=centered_pred.astype(np.float32),compression="lzf")
            print(f"Scored predicted pseudobulk profiles for receiver pool {pool}",flush=True)
    rows=[]
    model_names=list(MODELS.values())+list(NULL_MODELS)
    for model_name in model_names:
        for method in METHODS:
            for g in targets:
                locus=str(loci[g]);pool=approved[locus]["receiver_pool"] if locus in approved else "All"
                raw,truth=pool_truth[pool];raw_pred,pred=predictions[(model_name,method,pool)]
                panel_scores=[];sign_scores=[]
                for key,(indices,weights) in pool_panels[pool].items():
                    if key[1]!=locus:continue
                    rho,degenerate=score_correlation(truth[g,indices],pred[g,indices],weights)
                    panel_scores.append(rho)
                    mask=pool_significance[pool][key]
                    if mask.any():sign_scores.append(float(np.mean(np.sign(truth[g,mask])==np.sign(pred[g,mask]))))
                assert panel_scores,f"Missing frozen scoring panel for {locus}/{pool}"
                rho=float(np.mean(panel_scores))
                raw_spearman,raw_degenerate=score_correlation(raw[g],raw_pred[g])
                centered_spearman,degenerate=score_correlation(truth[g],pred[g])
                normalizer=float(approved[locus]["r_ceil_full"]) if locus in approved else float(ceiling.loc[locus,"r_ceil_full"])
                row={"model":model_name,"intervention":method,"locus":locus,"receiver_pool":pool,
                    "n_edited_cells":pool_counts[pool][locus],"spearman_raw":raw_spearman,"spearman_systema":centered_spearman,
                    "spearman_de_weighted":rho,"rho_model":rho,"directional_sign_precision_fdr05":float(np.mean(sign_scores)) if sign_scores else np.nan,
                    "r_ceil_full":normalizer,"ceiling_normalized_score":rho/normalizer if normalizer>0 else np.nan,
                    "n_scoring_partitions":len(panel_scores),"metric_status":"constant_prediction_scored_zero" if degenerate else "finite",
                    "ci_verified_11":bool(ceiling.loc[locus,"ci_verified_11"]),"evaluation_scope":"supplementary_all",
                    "diagnostic_only_lrrk2":locus=="Lrrk2","uses_test_response_labels":model_name=="systema_pan_centroid"}
                rows.append(row)
                if locus in approved:rows.append({**row,"evaluation_scope":"primary_high"})
    table=pd.DataFrame(rows)
    table.to_csv("outputs/phase2_zero_shot_metrics.csv",index=False)
    Path("results").mkdir(exist_ok=True)
    table.to_parquet("results/zeroshot_benchmark.parquet",index=False)
    table[table.model.isin(NULL_MODELS+("linear_cis_shift",))].to_parquet("results/baselines_benchmark.parquet",index=False)
    primary=table[table.evaluation_scope=="primary_high"]
    summary=primary.groupby(["model","intervention"],sort=False).agg(n_primary_loci=("locus","nunique"),
        de_weighted_spearman=("spearman_de_weighted","mean"),raw_spearman=("spearman_raw","mean"),
        centered_spearman=("spearman_systema","mean"),sign_precision_fdr05=("directional_sign_precision_fdr05","mean"),
        ceiling_normalized_score=("ceiling_normalized_score","mean")).reset_index()
    ci11=primary[primary.ci_verified_11].groupby(["model","intervention"]).ceiling_normalized_score.mean()
    summary["ci11_ceiling_normalized_score"]=[ci11.loc[(r.model,r.intervention)] for _,r in summary.iterrows()]
    summary.to_csv("outputs/phase2_benchmark_summary.csv",index=False)
    audit={"task":"T06","status":"passed","n_matched_centers":len(all_centers),"n_prediction_loci_including_ntc":len(loci),
        "primary_loci":manifest["high_loci"],"extra_diagnostic_locus":"Lrrk2","n_output_genes":len(genes),
        "n_models":len(model_names),"n_interventions":len(METHODS),"all_predictions_out_of_animal":True,
        "score_gene_panels":"frozen T03 discovery-half Top-200 panels/weights; full-cohort out-of-animal model and true pseudobulks; equal average across panels",
        "sign_precision":"frozen discovery-half working FDR<0.05 masks, recomputed with the exact T03 delta-method formula",
        "ceiling_normalization":"rho_model / approved sqrt(rho_full), never clipped; ci_verified_11 is sensitivity only",
        "null_metric_policy":"Spearman is mathematically undefined for a constant prediction; operational score is zero, explicitly flagged",
        "response_label_baseline":"systema_pan_centroid is test-derived diagnostic only and cancels exactly under Systema centering",
        "prediction_aggregation":"mean linear-normalized receiver change anchored to exact T02 matched-control pool means, clipped nonnegative, precision-pooled before log2FC",
        "primary_evaluation_manifest_sha256_unchanged":hashlib.sha256(manifest_path.read_bytes()).hexdigest()}
    assert manifest_path.read_bytes()==manifest_bytes
    Path("outputs/t06_scoring_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":main()
