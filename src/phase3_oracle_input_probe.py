"""Exercise the actual full-width Oracle-Cis constructor before inference."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import h5py,numpy as np,torch
from src.phase2_runtime import FrozenData,save_json
from src.phase3_runtime import oracle_sender_states,ORACLE_METHODS


def main():
    data=FrozenData("GSM9659883",training=False)
    pack=np.load("data/processed/phase2_graphs/evaluation.npz")
    centers=pack["centers"];controls=pack["controls"];labels=pack["center_labels"].astype(str)
    ids=torch.as_tensor(controls,device=data.device,dtype=torch.long)
    wt=torch.expm1(data.x[ids]).mean(1).float()
    states,_=oracle_sender_states(data,centers,labels,wt)
    original=wt.cpu().numpy();actual=torch.expm1(data.x[torch.as_tensor(centers,device=data.device)]).cpu().numpy()
    expected=original.copy();subtypes=data.obs.cell_type.astype(str).to_numpy()[centers]
    mice=data.obs.mouse_id.astype(str).to_numpy()[centers];sizes=[]
    for locus in np.unique(labels):
        if locus=="safe_harbour_ntc":continue
        for subtype in np.unique(subtypes[labels==locus]):
            rows=np.flatnonzero((labels==locus)&(subtypes==subtype)&(mice==data.heldout))
            if len(rows):expected[rows]=actual[rows].mean(axis=0);sizes.append(len(rows))
    with h5py.File("data/processed/phase3_input.h5","r") as source:
        lr=source["lr_mask"][:][data.full_indices];intra=source["strict_intracellular_mask"][:][data.full_indices]
    references=[expected,np.where(lr[None],expected,original),np.where(intra[None],expected,original)]
    for method,reference in zip(ORACLE_METHODS,references):
        observed=states[method].cpu().numpy()
        assert observed.shape==(len(centers),len(data.features)) and np.isfinite(observed).all()
        np.testing.assert_allclose(observed,reference,rtol=3e-6,atol=3e-6)
        unchanged=(mice!=data.heldout)|(labels=="safe_harbour_ntc")
        np.testing.assert_array_equal(observed[unchanged],original[unchanged])
    result={"status":"passed","device":"cuda","n_centers":len(centers),"n_features":len(data.features),
        "n_groups":len(sizes),"largest_group":max(sizes),"oracle_methods":list(ORACLE_METHODS),
        "independent_numpy_reference":True,"unchanged_ntc_and_other_animals":True}
    save_json("outputs/phase3_oracle_input_preflight.json",result);print(json.dumps(result),flush=True)


if __name__=="__main__":main()
