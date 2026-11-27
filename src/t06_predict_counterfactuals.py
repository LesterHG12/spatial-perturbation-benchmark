"""One frozen model/fold: counterfactual receiver shifts on all matched centers."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import time
import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch
from src.phase2_runtime import FrozenData,deadline_check,save_json
from src.phase2_models import NativeSpatialModel
from src.phase2_interventions import sender_states,METHODS
from src.trans_pools import NEURONAL_TYPES,GLIAL_TYPES


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--heldout",required=True)
    parser.add_argument("--model",choices=["cellina_mlp","cellina_gat","spatialprop","linear_cis_shift","refspatialvae"],required=True)
    parser.add_argument("--ref-run-dir",type=Path,help="Reference VAE checkpoint and result directory")
    parser.add_argument("--batch-size",type=int,default=256)
    intervention=parser.add_mutually_exclusive_group()
    intervention.add_argument("--oracle",action="store_true")
    intervention.add_argument("--tcis-pilot-dir",type=Path,help="Colab T10 pilot folder with the frozen training panel and fitted shifts")
    parser.add_argument("--capture-spectral",action="store_true")
    args=parser.parse_args();started=time.time()
    reference = args.model == "refspatialvae"
    if reference and (args.ref_run_dir is None or args.tcis_pilot_dir is None):
        parser.error("Reference T10 prediction requires --ref-run-dir and --tcis-pilot-dir")
    if args.tcis_pilot_dir and (args.heldout!="GSM9659883" or args.model=="linear_cis_shift" or args.capture_spectral):
        parser.error("The T10 pilot supports saved native Mouse 2 models without spectral capture")
    data=FrozenData(args.heldout,training=False)
    saved=np.load("data/processed/phase2_graphs/evaluation.npz")
    pack={key:saved[key] for key in saved.files}
    centers,controls=pack["centers"],pack["controls"]
    labels=pack["center_labels"].astype(str)
    params=np.load(f"outputs/phase2_baselines/{args.heldout}.npz")
    wt,lib,states,dose,state_audit=sender_states(data,centers,controls,labels,params)
    methods=METHODS
    if args.oracle:
        assert args.model!="linear_cis_shift"
        from src.phase3_runtime import oracle_sender_states,ORACLE_METHODS
        states,state_audit=oracle_sender_states(data,centers,labels,wt);methods=ORACLE_METHODS
    if args.tcis_pilot_dir:
        from src.t10_cis_pilot import pilot_sender_states
        hard_zero=states["hard_zero"]
        states,state_audit=pilot_sender_states(data,labels,wt,args.tcis_pilot_dir)
        if reference:
            # The frozen Systema centroid includes every targeting locus.
            # For unsupported loci retain the same reference hard-zero prediction.
            supported=torch.as_tensor(np.isin(labels,state_audit["fitted_loci"]),device=data.device)
            states={name:torch.where(supported[:,None],value,hard_zero) for name,value in states.items()}
            states={"hard_zero":hard_zero,**states}
        methods=tuple(states)
    spectral=None
    if args.capture_spectral:
        assert args.heldout=="GSM9659883" and not args.oracle
        from src.phase3_runtime import SpectralAccumulator
        spectral=SpectralAccumulator(len(pack["roots"]),len(data.genes))
    center_mice=data.obs.mouse_id.astype(str).to_numpy()[centers]
    eligible_cases=center_mice==args.heldout
    if args.tcis_pilot_dir and not reference:
        eligible_cases &= np.isin(labels,state_audit["fitted_loci"])
    selected_cases=np.flatnonzero(eligible_cases)
    local_case=np.full(len(centers),-1,int);local_case[selected_cases]=np.arange(len(selected_cases))
    rows=np.flatnonzero(eligible_cases[pack["case_index"]])
    root_types=data.obs.cell_type.astype(str).to_numpy()[pack["roots"]]
    pool_masks=[np.ones(len(rows),bool),np.isin(root_types[rows],list(NEURONAL_TYPES)),np.isin(root_types[rows],list(GLIAL_TYPES))]
    counts=np.zeros((3,len(selected_cases)),int)
    for p,mask in enumerate(pool_masks):
        counts[p]=np.bincount(local_case[pack["case_index"][rows[mask]]],minlength=len(selected_cases))
    variants=[args.model] if args.model!="spatialprop" else ["spatialprop_raw","spatialprop_tempered"]
    sums={variant:{method:torch.zeros((3,len(selected_cases),len(data.genes)),device="cuda") for method in methods} for variant in variants}
    if reference:
        from src.ref_spatial_vae import RefSpatialVAE
        from src.t05_quality import assert_training_sanity
        train_audit=json.loads((args.ref_run_dir/"training_audit.json").read_text())
        assert_training_sanity(train_audit)
        checkpoint=torch.load(args.ref_run_dir/f"{args.model}_{args.heldout}.pt",map_location="cpu",weights_only=False)
        assert checkpoint["kind"]==args.model and checkpoint["heldout"]==args.heldout
        assert checkpoint["run_id"]==train_audit["run_id"]
        assert checkpoint["epoch"]==train_audit["best_epoch"]
        np.testing.assert_array_equal(checkpoint["full_gene_indices"],data.full_indices)
        model=RefSpatialVAE(checkpoint["n_features"],checkpoint["n_genes"],checkpoint["n_domains"]).to(data.device)
        model.load_state_dict(checkpoint["state_dict"]);model.eval()
    elif args.model!="linear_cis_shift":
        checkpoint=torch.load(f"outputs/phase2_checkpoints/{args.model}_{args.heldout}.pt",map_location="cuda",weights_only=False)
        model=NativeSpatialModel(checkpoint["kind"],checkpoint["n_features"],checkpoint["n_genes"],checkpoint["n_domains"]).to("cuda")
        model.load_state_dict(checkpoint["state_dict"]);model.eval()
    else:
        beta=torch.as_tensor(params["cis_beta"],device="cuda")
    type_means=torch.as_tensor(params["type_means"],device="cuda")
    type_codes=pd.Index(params["types"].astype(str)).get_indexer(data.obs.cell_type.astype(str))
    target_codes=pd.Index(params["targets"].astype(str)).get_indexer(labels)
    if args.model in {"cellina_mlp","refspatialvae"}:
        negative=(data.obs.guide_umi_count.to_numpy()==0)&~data.obs.is_perturbed.to_numpy()&data.obs.analysis_eligible.to_numpy()
        unique_roots=np.unique(pack["roots"])
        root_lookup=np.full(len(data.obs),-1,int);root_lookup[unique_roots]=np.arange(len(unique_roots))
        local_graph=data.graph[unique_roots].tocoo()
        keep=negative[local_graph.col]
        operator=torch.sparse_coo_tensor(torch.as_tensor(np.vstack([local_graph.row[keep],local_graph.col[keep]]),device="cuda"),
            torch.ones(int(keep.sum()),device="cuda"),(len(unique_roots),len(data.obs))).coalesce()
        negative_sum=torch.sparse.mm(operator,data.x)
        degree=np.bincount(local_graph.row[keep],minlength=len(unique_roots))
        directly_connected=np.asarray(data.graph[pack["roots"],centers[pack["case_index"]]]).ravel()>0
    if args.model=="spatialprop":
        from spatial_gnn.utils.perturbation_utils import temper
    with torch.inference_mode():
        for offset in range(0,len(rows),args.batch_size):
            deadline_check();chosen=rows[offset:offset+args.batch_size]
            case=pack["case_index"][chosen]
            case_gpu=torch.as_tensor(case,device="cuda")
            local_gpu=torch.as_tensor(local_case[case],device="cuda",dtype=torch.long)
            receiver=pack["roots"][chosen]
            receiver_gpu=torch.as_tensor(receiver,device="cuda",dtype=torch.long)
            n=len(chosen)
            masks=[np.ones(n,bool),np.isin(root_types[chosen],list(NEURONAL_TYPES)),np.isin(root_types[chosen],list(GLIAL_TYPES))]
            ct_gpu=torch.as_tensor(type_codes[receiver],device="cuda",dtype=torch.long)
            if args.model in {"cellina_mlp","refspatialvae"}:
                lookup=torch.as_tensor(root_lookup[receiver],device="cuda")
                connected=torch.as_tensor(directly_connected[chosen],device="cuda")
                denominator=torch.as_tensor(degree[root_lookup[receiver]],device="cuda")+connected
                factual_spatial=(negative_sum[lookup]+torch.log1p(wt[case_gpu])*connected[:,None])/denominator[:,None].clamp_min(1)
                factual,_=model.predict_counterfactual(data.count_features[receiver_gpu],factual_spatial,data.library[receiver_gpu])
            elif args.model in {"cellina_gat","spatialprop"}:
                nodes,edge,batch,roots=data.graph_batch(pack,chosen,args.model=="cellina_gat")
                node_case=case_gpu[batch]
                focal=nodes==torch.as_tensor(centers,device="cuda")[node_case]
                factual_x=data.x[nodes].clone();factual_count=data.count_features[nodes].clone()
                factual_x[focal]=torch.log1p(wt[node_case[focal]])
                factual_count[focal]=wt[node_case[focal]]*lib[node_case[focal],None]/10000
                if args.model=="spatialprop":
                    factual_x[roots]=0
                    factual_log=model.spatialprop_forward(factual_x,edge,batch,roots).float()
                    factual=torch.expm1(factual_log.clamp_min(0))
                else:
                    factual,_=model.predict_counterfactual(factual_count,torch.expm1(factual_x),data.library[receiver_gpu],edge,n)
            for method in methods:
                if args.model=="linear_cis_shift":
                    g=torch.as_tensor(np.maximum(target_codes[case],0),device="cuda",dtype=torch.long)
                    delta_dose=torch.as_tensor(dose[method][case],device="cuda")
                    baseline=type_means[ct_gpu]
                    delta=torch.expm1((baseline+beta[ct_gpu,g]*delta_dose[:,None]).clamp_min(0))-torch.expm1(baseline)
                elif args.model in {"cellina_mlp","refspatialvae"}:
                    cf_spatial=(negative_sum[lookup]+torch.log1p(states[method][case_gpu])*connected[:,None])/denominator[:,None].clamp_min(1)
                    cf,_=model.predict_counterfactual(data.count_features[receiver_gpu],cf_spatial,data.library[receiver_gpu])
                    delta=cf-factual
                else:
                    cf_x=factual_x.clone();cf_count=factual_count.clone()
                    cf_x[focal]=torch.log1p(states[method][node_case[focal]])
                    cf_count[focal]=states[method][node_case[focal]]*lib[node_case[focal],None]/10000
                    if args.model=="spatialprop":
                        cf_log=model.spatialprop_forward(cf_x,edge,batch,roots).float()
                        cf=torch.expm1(cf_log.clamp_min(0));delta=cf-factual
                    else:
                        cf,_=model.predict_counterfactual(cf_count,torch.expm1(cf_x),data.library[receiver_gpu],edge,n)
                        delta=cf-factual
                values={variants[0]:delta}
                if args.model=="spatialprop":
                    baseline=type_means[ct_gpu]
                    tempered=temper(baseline,factual_log,cf_log,method="distribution_renormalize")
                    values["spatialprop_tempered"]=torch.expm1(tempered.clamp_min(0))-torch.expm1(baseline)
                unchanged=~torch.any(states[method][case_gpu]!=wt[case_gpu],dim=1)
                for value in values.values():value[unchanged]=0
                for variant,value in values.items():
                    assert torch.isfinite(value).all(),"Non-finite counterfactual receiver prediction"
                    if spectral:spectral.add(variant,method,chosen,value)
                    for p,mask in enumerate(masks):
                        keep=torch.as_tensor(mask,device="cuda")
                        sums[variant][method][p].index_add_(0,local_gpu[keep],value[keep].float())
            if (offset//args.batch_size)%10==0:
                print(f"T06 {args.model} {args.heldout}: {min(offset+n,len(rows))}/{len(rows)} receiver instances",flush=True)
    output=Path("outputs/t10_pilot_receiver_deltas" if args.tcis_pilot_dir else "outputs/phase3_receiver_deltas" if args.oracle else "outputs/phase2_receiver_deltas")
    if reference:
        output=args.ref_run_dir
    output.mkdir(exist_ok=True)
    path=output/f"{args.model}_{args.heldout}.h5"
    intermediate=path.with_suffix(".h5.tmp") if reference else path
    with h5py.File(intermediate,"w") as handle:
        handle.create_dataset("global_case_indices",data=selected_cases)
        handle.create_dataset("receiver_counts",data=counts)
        ad.io.write_elem(handle,"genes",data.genes)
        ad.io.write_elem(handle,"receiver_pools",np.array(["All","Neuronal","Glial"],str))
        for variant,methods in sums.items():
            for method,value in methods.items():
                means=(value.cpu().numpy()/np.maximum(counts[:,:,None],1)).astype(np.float32)
                handle.create_dataset(f"{variant}/{method}",data=means,compression="lzf")
    if reference:
        intermediate.replace(path)
    if spectral:spectral.finish(f"outputs/phase3_spectral_raw/{args.model}_{args.heldout}.csv")
    audit={"task":"T10_pilot_prediction" if args.tcis_pilot_dir else "T07_prediction" if args.oracle else "T06_prediction","model":args.model,"heldout_mouse":args.heldout,"n_case_centers":len(selected_cases),
        "n_receiver_instances":len(rows),"n_output_genes":len(data.genes),"state_audit":state_audit,
        "prediction_units":"mean change in linear-normalized receiver expression; downstream pooling anchored to the exact T02 matched control receiver means",
        "posterior_policy":"deterministic posterior means, identical factual/counterfactual receiver state and library",
        "spatialprop_tempering":"native distribution_renormalize, train-only subtype mean as unperturbed calibration baseline" if args.model=="spatialprop" else None,
        "Lrrk2_centers_predicted":int((labels[selected_cases]=="Lrrk2").sum()),"all_17_targeting_loci_predicted":not bool(args.tcis_pilot_dir),
        "elapsed_seconds":time.time()-started,"output":str(path)}
    audit_dir="t10_pilot_receiver_deltas" if args.tcis_pilot_dir else "phase3_training" if args.oracle else "phase2_training"
    audit_path=Path(f"outputs/{audit_dir}/{args.model}_{args.heldout}_prediction_audit.json")
    if reference:
        audit["task"]="T10_reference_prediction"
        audit["all_17_targeting_loci_predicted"]=len(set(labels[selected_cases])-{"safe_harbour_ntc"})==17
        audit["checkpoint_epoch"]=checkpoint["epoch"]
        audit["checkpoint_run_id"]=checkpoint["run_id"]
        audit_path=output/"prediction_audit.json"
    save_json(audit_path,audit)
    print(json.dumps(audit),flush=True)


if __name__=="__main__":main()
