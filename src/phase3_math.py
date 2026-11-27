"""Diagnostic projections and exact low-rank Jacobian norms."""
import numpy as np

BANDS=(("macro",0.,0.004),("meso",0.004,0.02),("micro",0.02,0.1))


def orthogonal_block(matrix,previous=None):
    matrix=np.asarray(matrix,np.float64)
    if previous is not None and previous.shape[1]:
        for _ in range(2):matrix=matrix-previous@(previous.T@matrix)
    u,s,_=np.linalg.svd(matrix,full_matrices=False)
    rank=int((s>max(float(s[0]) if len(s) else 0.,1.)*1e-10).sum())
    return u[:,:rank]


def spectral_bases(xy,regions,seed=42):
    xy=np.asarray(xy,np.float64);xy=xy-xy.mean(axis=0)
    rng=np.random.default_rng(seed);basis=np.ones((len(xy),1))/np.sqrt(len(xy));ranges={};start=0
    for name,low,high in BANDS:
        directions=rng.normal(size=(8,2));directions/=np.linalg.norm(directions,axis=1,keepdims=True)
        frequency=rng.uniform(max(low,1e-7),high,size=8)
        phase=2*np.pi*xy@(directions*frequency[:,None]).T
        features=np.column_stack([np.sin(phase),np.cos(phase)])
        block=orthogonal_block(features,basis)
        basis=np.column_stack([basis,block]);ranges[name]=(start,basis.shape[1]);start=basis.shape[1]
    categories=np.unique(regions)
    categorical=orthogonal_block(np.column_stack([np.asarray(regions)==label for label in categories]))
    assert np.allclose(basis.T@basis,np.eye(basis.shape[1]),atol=1e-8)
    return basis,categorical,ranges


def exact_column_mass(output_jacobian,bottleneck_jacobian):
    """A:[batch,G,K], B:[batch,K,F]; returns diag((AB)^T AB) exactly."""
    import torch
    gram=torch.bmm(output_jacobian.transpose(1,2),output_jacobian)
    return (bottleneck_jacobian*torch.bmm(gram,bottleneck_jacobian)).sum(1).clamp_min(0)


def fractions_from_coefficients(total,coefficients,region_coefficients,ranges):
    total=float(total);energies={name:float(np.square(coefficients[a:b]).sum()) for name,(a,b) in ranges.items()}
    intercept=float(np.square(coefficients[0]).sum());centered=max(total-intercept,0.)
    region_energy=float(np.square(region_coefficients).sum())
    ratio=lambda x,d:float(np.clip(x/d,0,1)) if d>1e-20 else 0.
    return {"total_energy":total,"zero_shift":total<=1e-20,
            **{f"{name}_energy_fraction":ratio(value,total) for name,value in energies.items()},
            "residual_energy_fraction":ratio(max(total-sum(energies.values()),0),total),
            "centered_macro_energy_fraction":ratio(max(energies["macro"]-intercept,0),centered),
            "anatomical_region_r2":ratio(max(region_energy-intercept,0),centered),
            "centered_zero_shift":centered<=1e-20}
