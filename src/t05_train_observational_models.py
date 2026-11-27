"""Train one native model/fold on Prime GPU; val_ctrl is early stopping only."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from src.phase2_models import NativeSpatialModel,vae_loss
from src.phase2_runtime import FrozenData,deadline_check,save_json
from src.t05_quality import quality_gates,zone_diagnostic_flag,RULE


def probe(model,data,train_pack,val_pack,batch_size):
    model.eval()
    records=[]
    rng=np.random.default_rng(42)
    for pack in [train_pack,val_pack]:
        labels=data.obs.anatomical_region.astype(str).to_numpy()[pack["roots"]]
        selected=[]
        for label in np.unique(labels):
            if label=="Unresolved":continue
            local=np.flatnonzero(labels==label)
            selected.extend(rng.choice(local,size=min(len(local),5000),replace=False))
        selected=np.asarray(selected,int)
        z,s=[],[]
        with torch.inference_mode():
            for offset in range(0,len(selected),batch_size):
                _,latent,_=data.forward(model,pack,selected[offset:offset+batch_size],True)
                z.append(latent["qzm"].float().cpu().numpy());s.append(latent["qsm"].float().cpu().numpy())
        records.append((np.vstack(z),np.vstack(s),labels[selected]))
    z1,s1,y1=records[0];z2,s2,y2=records[1]
    accuracy=[]
    for a,b in [(z1,z2),(np.column_stack([z1,s1]),np.column_stack([z2,s2]))]:
        estimator=LogisticRegression(max_iter=500,class_weight="balanced",C=1.,random_state=42).fit(a,y1)
        accuracy.append(float(balanced_accuracy_score(y2,estimator.predict(b))))
    return {"metric":"resolved-zone balanced accuracy; linear probes fit to train_ctrl, evaluated on val_ctrl",
            "z_balanced_accuracy":accuracy[0],"zs_balanced_accuracy":accuracy[1],
            "relative_zone_accuracy_drop":1-accuracy[0]/max(accuracy[1],1e-8),"train_probe_cells":len(y1),"val_probe_cells":len(y2)}


def validate(model,data,pack,batch_size,vae_objective=vae_loss):
    model.eval();sum_pred=np.zeros(len(data.genes));sum_true=np.zeros(len(data.genes))
    loss,total,cell_corr=0.,0,0.
    with torch.inference_mode():
        for offset in range(0,len(pack["roots"]),batch_size):
            deadline_check()
            rows=np.arange(offset,min(offset+batch_size,len(pack["roots"])))
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=model.kind!="refspatialvae"):
                ids,latent,result=data.forward(model,pack,rows,True)
            target=data.target_counts(ids)
            if model.kind=="spatialprop":
                truth=torch.log1p(target/data.library[ids,None]*10000)
                value=F.mse_loss(result.float(),truth)
                prediction=torch.expm1(result.float().clamp_min(0))
            else:
                _,value,_=vae_objective(model,latent,result,target,1.)
                prediction=result["px_rate"].float()/data.library[ids,None]*10000
            truth_linear=target/data.library[ids,None]*10000
            sum_pred+=prediction.sum(0).cpu().numpy();sum_true+=truth_linear.sum(0).cpu().numpy()
            a,b=torch.log1p(prediction),torch.log1p(truth_linear)
            a=a-a.mean(1,keepdim=True);b=b-b.mean(1,keepdim=True)
            correlation=(a*b).sum(1)/(a.square().sum(1)*b.square().sum(1)).sqrt().clamp_min(1e-12)
            cell_corr+=correlation.sum().item();loss+=value.item()*len(ids);total+=len(ids)
    return {"val_loss":loss/total,"val_recon_pearson":float(np.corrcoef(sum_pred,sum_true)[0,1]),
            "val_recon_definition":"Pearson of full-gene validation pseudobulk means in linear-normalized units",
            "val_mean_cell_lognorm_pearson":cell_corr/total,"n_validation_cells":total}


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--heldout",required=True)
    parser.add_argument("--model",choices=["cellina_mlp","cellina_gat","spatialprop"],required=True)
    parser.add_argument("--epochs",type=int,default=100);parser.add_argument("--batch-size",type=int,default=1024)
    args=parser.parse_args()
    data=FrozenData(args.heldout)
    train_pack,val_pack=data.load_pack("train"),data.load_pack("val")
    model=NativeSpatialModel(args.model,len(data.features),len(data.genes),len(data.domain_names)).to("cuda")
    # Upstream GNN seeds initialization internally. Batch order and all subsequent RNGs use 42.
    torch.manual_seed(42)
    disc_params=list(model.discriminator.parameters()) if args.model!="spatialprop" else []
    disc_ids={id(p) for p in disc_params}
    vae_parameters=[p for p in model.parameters() if id(p) not in disc_ids]
    optimizer=torch.optim.Adam(vae_parameters,lr=1e-3)
    d_optimizer=torch.optim.Adam(disc_params,lr=1e-3) if disc_params else None
    frequency=np.bincount(data.domains[data.train],minlength=len(data.domain_names))
    domain_weights=torch.as_tensor(1/np.sqrt(np.maximum(frequency,1)),dtype=torch.float32,device="cuda")
    domain_weights=domain_weights/domain_weights.mean()
    scales=None;warmup=[];history=[];best=float("inf");stale=0
    base=Path("outputs/phase2_checkpoints");base.mkdir(exist_ok=True)
    checkpoint=base/f"{args.model}_{args.heldout}.pt"
    rng=np.random.default_rng(42);started=time.time()
    for epoch in range(args.epochs):
        deadline_check();model.train();order=rng.permutation(len(data.train))
        total_loss,total=0.,0
        for start in range(0,len(order),args.batch_size):
            deadline_check();rows=order[start:start+args.batch_size]
            if len(rows)<2:continue
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                ids,latent,result=data.forward(model,train_pack,rows)
            target=data.target_counts(ids)
            if args.model=="spatialprop":
                loss=F.mse_loss(result.float(),torch.log1p(target/data.library[ids,None]*10000))
            else:
                vae,rec,kl=vae_loss(model,latent,result,target,min(1.,epoch/20))
                labels=torch.as_tensor(data.domains[ids.cpu().numpy()],dtype=torch.long,device="cuda")
                if epoch>0:
                    for parameter in disc_params:parameter.requires_grad=True
                    d_optimizer.zero_grad(set_to_none=True)
                    disc=F.cross_entropy(model.discriminator(latent["z"].detach().float()),labels,weight=domain_weights)
                    disc.backward();torch.nn.utils.clip_grad_norm_(disc_params,10);d_optimizer.step()
                for parameter in disc_params:parameter.requires_grad=False
                fool=-F.cross_entropy(model.discriminator(latent["z"].float()),labels,weight=domain_weights)
                spatial=F.cross_entropy(model.s_classifier(latent["s"].float()),labels,weight=domain_weights)
                if epoch==0:
                    warmup.append([rec.item(),abs(fool.item()),spatial.item()])
                    loss=vae
                else:
                    loss=vae+scales[0]*fool+scales[1]*spatial
            if not torch.isfinite(loss):raise FloatingPointError("Non-finite observational training loss")
            if epoch>0 or args.model=="spatialprop":
                loss.backward();torch.nn.utils.clip_grad_norm_(vae_parameters,10);optimizer.step()
            total_loss+=loss.item()*len(ids);total+=len(ids)
        if epoch==0 and args.model!="spatialprop":
            averages=np.asarray(warmup).mean(axis=0);scales=[float(averages[0]/max(averages[i],1e-6)) for i in [1,2]]
        metrics=validate(model,data,val_pack,args.batch_size)
        record={"epoch":epoch,"train_loss":total_loss/total,**metrics,"elapsed_seconds":time.time()-started}
        history.append(record);print(json.dumps({"model":args.model,"heldout":args.heldout,**record}),flush=True)
        if (epoch>0 or args.model=="spatialprop") and metrics["val_loss"]<best-1e-4:
            best=metrics["val_loss"];stale=0
            torch.save({"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},"kind":args.model,
                "n_features":len(data.features),"n_genes":len(data.genes),"n_domains":len(data.domain_names),
                "feature_indices":data.features,"full_gene_indices":data.full_indices,"heldout":args.heldout,
                "epoch":epoch,"validation":metrics,"scales":scales},checkpoint)
        else:stale+=1
        save_json(f"outputs/phase2_training/{args.model}_{args.heldout}_history.json",history)
        if epoch>=20 and stale>=12:break
    saved=torch.load(checkpoint,map_location="cuda",weights_only=False);model.load_state_dict(saved["state_dict"])
    quality=quality_gates(saved["validation"])
    zone=None
    if args.model!="spatialprop":
        try:zone=probe(model,data,train_pack,val_pack,args.batch_size)
        except ValueError as error:
            zone={"status":"not_estimable","reason":str(error),"z_balanced_accuracy":None,
                  "zs_balanced_accuracy":None,"relative_zone_accuracy_drop":None}
    audit={"task":"T05","model":args.model,"heldout_mouse":args.heldout,"status":"passed" if all(quality.values()) else "failed_quality_gate",
        "quality_gates":quality,"zone_probe_is_gating":False,"training_sanity_rule":RULE,
        "diagnostic_flags":{"zone_probe_drop_ge_40pct":zone_diagnostic_flag(zone)},
        "validation":saved["validation"],"probe":zone,"best_epoch":saved["epoch"],"epochs_run":len(history),
        "train_cells":len(data.train),"validation_cells":len(data.val),"train_targeting_cells":0,"train_graph_nodes_all_clean":True,
        "input_features":len(data.features),"output_genes":len(data.genes),"native_initialization_seed":model.native_initialization_seed,
        "latent_dimensions":{"z":32,"s":16} if args.model!="spatialprop" else None,
        "native_modules":"pinned external repository modules; encoder input dimensions and full-gene readout dimensions explicitly adapted",
        "disentanglement":"native-style normalized adversarial CE on z and supervised CE on s for composite cell_type|anatomical_region; lambda=1; no coordinate/macro/orthogonality fix",
        "loss":"native NB + warmup KL" if args.model!="spatialprop" else "native GIN neighborhood reconstruction MSE on log1p normalized expression, focal node masked",
        "checkpoint":str(checkpoint),"elapsed_seconds":time.time()-started,
        "spatialprop_execution":"native GIN fused torch CSR aggregation in FP32; same graph, parameters, loss and batch size" if args.model=="spatialprop" else None}
    save_json(f"outputs/phase2_training/{args.model}_{args.heldout}_audit.json",audit)
    print(json.dumps(audit),flush=True)
    assert all(quality.values()),"T05 observational quality gate failed; downstream modeling remains stopped"


if __name__=="__main__":main()
