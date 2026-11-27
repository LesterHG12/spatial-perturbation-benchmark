"""Small native forward/derivative equivalence checks; no fitting."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from src.phase2_models import NativeSpatialModel
from src.phase3_jacobian import cross_cell_factors
from src.phase3_math import exact_column_mass


def verify_factorization(kind,device):
    torch.manual_seed(42);model=NativeSpatialModel(kind,10,20,4).to(device).eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    if kind=="cellina_mlp":
        counts=torch.ones((2,10),device=device)*2;lognorm=torch.rand((2,10),device=device)+0.2
        mean=torch.rand((2,10),device=device)+0.4;degree=torch.ones(2,device=device)*3
        roots=torch.arange(2,device=device);positions=roots;edge=batch=None;library=torch.ones(2,device=device)*100
    else:
        counts=torch.ones((6,10),device=device)*2;lognorm=torch.rand((6,10),device=device)+0.2
        mean=degree=None;roots=torch.tensor([0,3],device=device);positions=torch.tensor([1,4],device=device)
        edge=torch.tensor([[1,2,0,2,4,5,3,5],[0,0,1,1,3,3,4,4]],device=device)
        batch=torch.tensor([0,0,0,1,1,1],device=device);library=torch.ones(2,device=device)*100
        if kind=="cellina_gat":
            order=torch.tensor([0,3,1,2,4,5],device=device);inverse=torch.argsort(order)
            counts,lognorm,batch=counts[order],lognorm[order],batch[order]
            edge=inverse[edge];roots=inverse[roots];positions=inverse[positions]
    a,b=cross_cell_factors(model,counts,lognorm,edge,batch,roots,positions,library,mean,degree)
    def reference(sender):
        if kind=="cellina_mlp":
            spatial=mean+(torch.log1p(sender)-lognorm[positions])/degree[:,None]
            output=model.encode(counts,spatial)
        else:
            changed=lognorm.clone();changed[positions]=torch.log1p(sender)
            if kind=="spatialprop":return torch.expm1(model.spatialprop_forward(changed.index_fill(0,roots,0),edge,batch,roots).clamp_min(0))
            output=model.encode(counts,torch.expm1(changed),edge,len(roots))
        decoded=model.decode(output,library,deterministic=True)
        return decoded["px_rate"]/library[:,None]*10000
    whole=torch.autograd.functional.jacobian(reference,torch.expm1(lognorm[positions]),vectorize=False)
    exact=torch.stack([whole[i,:,i,:] for i in range(2)])
    torch.testing.assert_close(torch.bmm(a,b),exact,rtol=3e-4,atol=3e-4)
    torch.testing.assert_close(exact_column_mass(a,b),exact.square().sum(1),rtol=5e-4,atol=1e-4)
    return {"model":kind,"exact_full_jacobian_parity":True,"input_features":10,"output_genes":20}


if __name__=="__main__":
    assert torch.cuda.is_available(),"Native Phase 3 execution preflight belongs on the authorized GPU pod"
    torch.backends.cuda.matmul.allow_tf32=False
    report=[verify_factorization(kind,"cuda") for kind in ["cellina_mlp","cellina_gat","spatialprop"]]
    (ROOT/"outputs/phase3_native_api_smoke.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)
