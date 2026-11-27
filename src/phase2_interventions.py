"""Control-only sender baselines and explicitly defined observational interventions."""
import numpy as np
import pandas as pd
import torch

METHODS=("hard_zero","quantile_01","type_swap")


def sender_states(data,centers,controls,labels,parameters):
    control_ids=torch.as_tensor(controls,dtype=torch.long,device=data.device)
    norm=torch.expm1(data.x[control_ids]).mean(1).float()
    library=data.library[control_ids].mean(1).float()
    original=norm.cpu().numpy()
    states={method:original.copy() for method in METHODS}
    dose={method:np.zeros(len(centers),np.float32) for method in METHODS}
    target_positions=pd.Index(data.genes[data.full_indices]).get_indexer(labels)
    donors=parameters["donor_profiles"][:,data.features]
    donor_types=parameters["donor_types"].astype(str)
    subtypes=data.obs.cell_type.astype(str).to_numpy()[centers]
    target_names=list(parameters["targets"].astype(str))
    q=parameters["q01_lognorm"]
    no_donor=0
    for i,(locus,position) in enumerate(zip(labels,target_positions)):
        if locus=="safe_harbour_ntc":continue
        assert position>=0
        states["hard_zero"][i,position]=0
        states["quantile_01"][i,position]=min(original[i,position],float(np.expm1(q[target_names.index(locus)])))
        candidates=np.flatnonzero((donor_types==subtypes[i])&(donors[:,position]<original[i,position]))
        if len(candidates):
            differences=np.log1p(donors[candidates])-np.log1p(original[i])
            differences[:,position]=0
            selected=candidates[np.argmin((differences*differences).sum(axis=1))]
            states["type_swap"][i]=donors[selected]
        else:no_donor+=1
        for method in METHODS:
            dose[method][i]=np.log1p(states[method][i,position])-np.log1p(original[i,position])
    audit={"sender_controls_per_center":controls.shape[1],"edited_expression_used_as_sender_input":False,
           "type_swap_no_lower_target_donor":no_donor,
           "changed_sender_fraction":{method:float(np.any(states[method]!=original,axis=1).mean()) for method in METHODS},
           "q01_zero_target_genes":int((q==0).sum()),"n_target_genes":len(q)}
    return norm,library,{method:torch.as_tensor(value,device=data.device) for method,value in states.items()},dose,audit
