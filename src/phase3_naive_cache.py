"""Reuse exact GPU-produced naive deltas; CPU pooling never reruns a model."""
import numpy as np
import pandas as pd


def pooled_log2fc(prediction,model,method,pool_id,positions,controls,weights,labels,n_loci):
    local=pd.Index(prediction["global_case_indices"][:]).get_indexer(positions)
    assert (local>=0).all()
    ordered,inverse=np.unique(local,return_inverse=True)
    delta=prediction[f"{model}/{method}"][pool_id,ordered,:][inverse]
    case=controls+delta
    np.maximum(case,0,out=case)
    effect=[]
    for g in range(n_loci):
        chosen=labels==g
        assert chosen.any()
        a=np.average(case[chosen],axis=0,weights=weights[chosen])
        b=np.average(controls[chosen],axis=0,weights=weights[chosen])
        effect.append(np.log2((a+1e-6)/(b+1e-6)))
    return np.vstack(effect)
