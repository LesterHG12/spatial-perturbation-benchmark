"""Oracle inputs and streaming full-response spectral projections on CUDA."""
import json
from pathlib import Path
import h5py,numpy as np,pandas as pd,torch
from src.phase3_math import fractions_from_coefficients

ORACLE_METHODS=("oracle_full","oracle_secretome_surfaceome","oracle_intracellular")


def copy_empirical_group_mean(destination,source,rows):
    """Explicit 2-D index_copy avoids CUDA advanced-assignment broadcasting."""
    ids=torch.as_tensor(rows,device=destination.device,dtype=torch.long)
    if not ids.numel():return
    assert source.shape==destination.shape and source.ndim==2
    mean=source.index_select(0,ids).mean(0,keepdim=True)
    values=mean.expand(ids.numel(),-1).contiguous()
    assert values.shape==(ids.numel(),destination.shape[1])
    destination.index_copy_(0,ids,values)


def oracle_sender_states(data,centers,labels,wt):
    assert data.heldout=="GSM9659883"
    labels=np.asarray(labels,str);subtype=data.obs.cell_type.astype(str).to_numpy()[centers]
    mouse=data.obs.mouse_id.astype(str).to_numpy()[centers]
    full=wt.contiguous().clone();actual=torch.expm1(data.x[torch.as_tensor(centers,device=data.device)])
    for locus in np.unique(labels):
        if locus=="safe_harbour_ntc":continue
        for cell_type in np.unique(subtype[labels==locus]):
            rows=np.flatnonzero((labels==locus)&(subtype==cell_type)&(mouse==data.heldout))
            copy_empirical_group_mean(full,actual,rows)
    with h5py.File("data/processed/phase3_input.h5","r") as source:
        lr=torch.as_tensor(source["lr_mask"][:][data.full_indices],device=data.device)
        intra=torch.as_tensor(source["strict_intracellular_mask"][:][data.full_indices],device=data.device)
    states={"oracle_full":full,"oracle_secretome_surfaceome":torch.where(lr[None],full,wt),
            "oracle_intracellular":torch.where(intra[None],full,wt)}
    audit={"edited_expression_used_as_sender_input":True,"oracle_diagnostic_only":True,
           "profile_scope":"locus/subtype means of held-out Mouse 2 verified single-target matched centers",
           "n_model_input_genes":len(data.features),"full_transcriptome_policy":"all native modeled input features; output scoring retains every biological gene",
           "n_lr_input_features":int(lr.sum()),"n_strict_intracellular_input_features":int(intra.sum()),
           "other_or_unknown_location_features":int((~lr&~intra).sum()),"receiver_state_and_library_fixed":True}
    return states,audit


class SpectralAccumulator:
    def __init__(self,n_receiver_rows,n_genes,device="cuda",buffer=None):
        self.device=device;self.n_genes=n_genes;self.groups={};self.records={}
        self.buffer=buffer or (lambda shape,dtype: torch.zeros(shape,dtype=dtype,device=self.device))
        with h5py.File("data/processed/phase3_input.h5","r") as source:
            for locus,group in source["spectral"].items():
                rows=group["rows"][:];lookup=np.full(n_receiver_rows,-1,int);lookup[rows]=np.arange(len(rows))
                self.groups[locus]={"lookup":lookup,"n":len(rows),"q":torch.as_tensor(group["q"][:],device=device),
                    "region_q":torch.as_tensor(group["region_q"][:],device=device),
                    "ranges":json.loads(group.attrs["ranges"]),"pool":group.attrs["receiver_pool"]}

    def add(self,model,method,global_rows,value):
        for locus,group in self.groups.items():
            local=group["lookup"][global_rows];keep=np.flatnonzero(local>=0)
            if not len(keep):continue
            key=(model,method,locus)
            if key not in self.records:
                self.records[key]={"coef":self.buffer((group["q"].shape[1],self.n_genes),torch.float64),
                    "region":self.buffer((group["region_q"].shape[1],self.n_genes),torch.float64),
                    "energy":torch.zeros((),dtype=torch.float64,device=self.device),"n":0}
            record=self.records[key];ids=torch.as_tensor(keep,device=self.device);pos=torch.as_tensor(local[keep],device=self.device)
            response=value[ids].double()
            record["coef"].add_(group["q"][pos].T@response)
            record["region"].add_(group["region_q"][pos].T@response)
            record["energy"].add_(response.square().sum());record["n"]+=len(keep)

    def finish(self,path):
        rows=[]
        for (model,method,locus),record in self.records.items():
            group=self.groups[locus];assert record["n"]==group["n"],"Incomplete receiver-level spectral capture"
            # Reduce on CUDA; move only scalar energies to the reporting helper.
            column_norm=record["coef"].square().sum(1).sqrt().cpu().numpy()[:,None]
            region_norm=record["region"].square().sum(1).sqrt().cpu().numpy()[:,None]
            fractions=fractions_from_coefficients(record["energy"].item(),column_norm,region_norm,group["ranges"])
            rows.append({"model":model,"intervention":method,"locus":locus,"receiver_pool":group["pool"],
                         "n_receiver_instances":record["n"],"n_output_genes":self.n_genes,**fractions})
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(path,index=False)
        return rows
