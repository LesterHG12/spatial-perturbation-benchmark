"""Exact full-output cross-cell Jacobian mass on 2,000 clean held-out edges."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import anndata as ad,h5py,numpy as np,pandas as pd,torch
from sklearn.metrics import roc_auc_score
from src.phase2_runtime import FrozenData,deadline_check,save_json
from src.phase2_models import NativeSpatialModel
from src.phase3_jacobian import cross_cell_factors
from src.phase3_math import exact_column_mass


def sample_edges(data,n=2000):
    eligible=np.zeros(len(data.obs),bool);eligible[data.val]=True
    eligible&=(data.obs.guide_umi_count.to_numpy()==0)&~data.obs.is_perturbed.to_numpy()
    coo=data.graph.tocoo();keep=eligible[coo.row]&eligible[coo.col]&(coo.row!=coo.col)
    receiver,sender=coo.row[keep],coo.col[keep]
    zones=data.obs.anatomical_region.astype(str).to_numpy()[receiver]
    rng=np.random.default_rng(42);chosen=[];categories=np.unique(zones)
    quota=n//len(categories)
    for zone in categories:
        ids=np.flatnonzero(zones==zone);chosen.extend(rng.choice(ids,min(len(ids),quota),replace=False))
    remaining=np.setdiff1d(np.arange(len(sender)),chosen)
    chosen=np.r_[chosen,rng.choice(remaining,n-len(chosen),replace=False)].astype(int)
    assert len(chosen)==n and len(np.unique(chosen))==n
    return sender[chosen],receiver[chosen],zones[chosen]


def control_mean(data,receiver):
    coo=data.graph[receiver].tocoo();keep=data.clean[coo.col]
    degree=np.bincount(coo.row[keep],minlength=len(receiver))
    assert (degree>0).all()
    edge=torch.as_tensor(np.vstack([coo.row[keep],coo.col[keep]]),device=data.device)
    value=torch.as_tensor(1/degree[coo.row[keep]],device=data.device,dtype=torch.float32)
    operator=torch.sparse_coo_tensor(edge,value,(len(receiver),len(data.obs))).coalesce()
    return torch.sparse.mm(operator,data.x),torch.as_tensor(degree,device=data.device)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--model",required=True,choices=["cellina_mlp","cellina_gat","spatialprop"])
    parser.add_argument("--batch-size",type=int,default=32);args=parser.parse_args();started=time.time()
    data=FrozenData("GSM9659883",training=False);torch.backends.cuda.matmul.allow_tf32=False
    pack=data.load_pack("val");sender,receiver,zones=sample_edges(data)
    lookup=np.full(len(data.obs),-1,int);lookup[data.val]=np.arange(len(data.val));root_rows=lookup[receiver]
    saved=torch.load(f"outputs/phase2_checkpoints/{args.model}_GSM9659883.pt",map_location="cuda",weights_only=False)
    model=NativeSpatialModel(args.model,saved["n_features"],saved["n_genes"],saved["n_domains"]).cuda().eval()
    model.load_state_dict(saved["state_dict"])
    for parameter in model.parameters():parameter.requires_grad_(False)
    with h5py.File("data/processed/phase3_input.h5","r") as source:
        all_gene_lr_fraction=float(source["lr_mask"][:].mean())
        masks={name:source[name][:][data.full_indices] for name in ["lr_mask","ligand_mask","receptor_mask","strict_intracellular_mask"]}
        pairs=ad.io.read_elem(source["lr_pairs"])
    feature_names=data.genes[data.full_indices];index=pd.Index(feature_names)
    supported=[]
    for _,pair in pairs.iterrows():
        ligand=index.get_indexer(pair.ligand.split("_"));receptor=index.get_indexer(pair.receptor.split("_"))
        if (ligand>=0).all() and (receptor>=0).all():supported.append((ligand,receptor))
    sender_expressed=data.count_features[torch.as_tensor(sender,device=data.device)].cpu().numpy()>0
    receiver_expressed=data.count_features[torch.as_tensor(receiver,device=data.device)].cpu().numpy()>0
    expressed_pair=np.zeros(len(sender),bool)
    for ligand,receptor in supported:expressed_pair|=sender_expressed[:,ligand].all(1)&receiver_expressed[:,receptor].all(1)
    total_feature=np.zeros(len(feature_names));edge_rows=[]
    for start in range(0,len(sender),args.batch_size):
        deadline_check();stop=min(start+args.batch_size,len(sender));receivers=receiver[start:stop];senders=sender[start:stop]
        rid=torch.as_tensor(receivers,device=data.device);sid=torch.as_tensor(senders,device=data.device)
        if args.model=="cellina_mlp":
            mean,degree=control_mean(data,receivers);n=stop-start
            a,b=cross_cell_factors(model,data.count_features[rid],data.x[sid],None,None,torch.arange(n,device=data.device),
                                   torch.arange(n,device=data.device),data.library[rid],mean,degree)
        else:
            nodes,edges,batch,roots=data.graph_batch(pack,root_rows[start:stop],args.model=="cellina_gat")
            match=nodes==sid[batch]
            assert torch.bincount(batch[match],minlength=stop-start).eq(1).all()
            positions=torch.nonzero(match).ravel()
            # GAT seed-first permutation preserves context order within each graph.
            positions=positions[torch.argsort(batch[positions])]
            a,b=cross_cell_factors(model,data.count_features[nodes],data.x[nodes],edges,batch,roots,positions,data.library[rid])
        mass=exact_column_mass(a,b).double().cpu().numpy();assert np.isfinite(mass).all()
        total_feature+=mass.sum(0)
        for j,value in enumerate(mass):
            total=float(value.sum());lr=float(value[masks["lr_mask"]].sum());intra=float(value[masks["strict_intracellular_mask"]].sum())
            edge_rows.append({"model":args.model,"sender":int(senders[j]),"receiver":int(receivers[j]),"anatomical_region":zones[start+j],
                "squared_frobenius_mass":total,"lr_mass":lr,"strict_intracellular_mass":intra,
                "sar_lr_union":lr/total if total>0 else 0.,"zero_jacobian":total==0,
                "expressed_curated_lr_pair":bool(expressed_pair[start+j])})
        print(f"T09 {args.model}: {stop}/{len(sender)} exact edge Jacobians",flush=True)
        del a,b
    directory=Path("outputs/phase3_jacobian");directory.mkdir(parents=True,exist_ok=True)
    edges=pd.DataFrame(edge_rows);edges.to_csv(directory/f"{args.model}_edges.csv",index=False)
    feature_table=pd.DataFrame({"gene":feature_names,"squared_frobenius_mass":total_feature,**masks})
    feature_table.to_csv(directory/f"{args.model}_genes.csv",index=False)
    total=float(total_feature.sum());defined=total>0
    fraction=lambda name:float(total_feature[masks[name]].sum()/total) if defined else 0.
    classes=edges.expressed_curated_lr_pair.nunique()
    audit={"task":"T09","model":args.model,"heldout_mouse":data.heldout,"n_edges":len(sender),"n_output_genes":len(data.genes),
        "n_input_features":len(feature_names),"exact_jacobian":True,"jacobian_units":"linear-normalized output RNA per linear-normalized sender RNA; fixed receiver state and library",
        "algorithm":"exact chain rule at 16D spatial latent / 128D GIN pooled state; full output-head Gram contraction, no stochastic estimator",
        "precision":"FP32 differentiation with TF32 disabled; norms accumulated in float64",
        "lr_union_mass_fraction":fraction("lr_mask"),"ligand_mass_fraction":fraction("ligand_mask"),"receptor_mass_fraction":fraction("receptor_mask"),
        "jacobian_mass_defined":defined,"total_squared_frobenius_mass":total,
        "strict_intracellular_mass_fraction":fraction("strict_intracellular_mask"),"non_lr_mass_fraction":1-fraction("lr_mask") if defined else 0.,
        "other_or_unknown_mass_fraction":1-fraction("lr_mask")-fraction("strict_intracellular_mask") if defined else 0.,
        "random_lr_feature_fraction":float(masks["lr_mask"].mean()),
        "random_lr_all_gene_fraction":all_gene_lr_fraction,
        "feature_selection_note":"LR prior was included in the trained input feature set; report the modeled-input and all-gene baselines separately. Unmodeled input columns have identically zero pipeline Jacobian.",
        "edge_lr_coexpression_auroc":float(roc_auc_score(edges.expressed_curated_lr_pair,edges.sar_lr_union)) if classes==2 else None,
        "auroc_status":"curated coexpression proxy, not causal edge ground truth" if classes==2 else "undefined_single_label_class",
        "supported_complex_lr_pairs":len(supported),"zero_jacobian_edges":int(edges.zero_jacobian.sum()),
        "all_edge_nodes_val_ctrl":True,"guide_positive_edge_nodes":0,"min_target_distance_um":float(data.obs.min_dist_to_targeting_cell_um.iloc[np.r_[sender,receiver]].min()),
        "marker_gene_mass":{gene:float(total_feature[index.get_loc(gene)]/total) if defined else 0. for gene in ["Sparc","Lrp1","Efna1","Efna2","Epha4"] if gene in index},
        "elapsed_seconds":time.time()-started}
    save_json(f"outputs/phase3_jacobian/{args.model}_audit.json",audit);print(json.dumps(audit),flush=True)


if __name__=="__main__":main()
