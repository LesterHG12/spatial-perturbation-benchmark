"""Exact cross-cell Jacobian factorization at native model bottlenecks."""
import torch


def cross_cell_factors(model,counts,lognorm,edge,batch,roots,sender_positions,library,mean=None,degree=None):
    """Return A=d(output)/d(h), B=d(h)/d(sender linear-normalized RNA).

    Disjoint graphs make summing the same bottleneck coordinate across a batch
    exact. The output includes every gene; no stochastic trace estimator is used.
    """
    assert model.training is False
    sender=torch.expm1(lognorm[sender_positions]).detach().requires_grad_(True)
    if model.kind in {"cellina_mlp", "refspatialvae"}:
        spatial=mean+(torch.log1p(sender)-lognorm[sender_positions])/degree[:,None]
        latent=model.encode(counts,spatial);hidden=latent["qsm"]
    else:
        changed=lognorm.detach().clone();changed[sender_positions]=torch.log1p(sender)
        if model.kind=="spatialprop":
            captured=[]
            hook=model.module.lin_base.register_forward_pre_hook(lambda module,inputs:captured.append(inputs[0]))
            try:output=model.spatialprop_forward(changed.index_fill(0,roots,0),edge,batch,roots)
            finally:hook.remove()
            assert len(captured)==1;hidden=captured[0]
        else:
            latent=model.encode(counts,torch.expm1(changed),edge,len(roots));hidden=latent["qsm"]
    k=hidden.shape[1]
    derivatives=[]
    for j in range(k):
        derivatives.append(torch.autograd.grad(hidden[:,j].sum(),sender,retain_graph=j+1<k)[0])
    b=torch.stack(derivatives,dim=1).detach()
    if model.kind=="spatialprop":
        derivative=torch.exp(output.detach().clamp_min(0))*(output.detach()>=0)
        a=derivative[:,:,None]*model.module.lin_base.weight.detach()[None]
    else:
        intrinsic=latent["qzm"].detach();spatial=hidden.detach()
        def decode(value):
            result=model.decode({"qzm":intrinsic,"qsm":value},library,deterministic=True)
            return result["px_rate"].float()/library[:,None].clamp_min(1)*10000
        tangents=[]
        for j in range(k):
            tangent=torch.zeros_like(spatial);tangent[:,j]=1
            tangents.append(torch.autograd.functional.jvp(decode,spatial,tangent,create_graph=False)[1])
        a=torch.stack(tangents,dim=-1).detach()
    assert a.shape[0]==b.shape[0] and a.shape[2]==b.shape[1]
    return a,b
