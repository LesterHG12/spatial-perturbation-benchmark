"""CPU-only observational baseline fits and donor states, always animal-blocked."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["OPENBLAS_NUM_THREADS"]="4"
os.environ["OMP_NUM_THREADS"]="4"
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
threadpool_limits(4)


def design(obs,graph,mask,types):
    codes = pd.Index(types).get_indexer(obs.cell_type.astype(str))
    onehot = sparse.csr_matrix((np.ones(len(obs)),(np.arange(len(obs)),codes)),shape=(len(obs),len(types)))
    clean_graph = graph @ sparse.diags(mask.astype(float))
    degree = np.asarray(clean_graph.sum(axis=1)).ravel()
    composition = sparse.diags(1/np.maximum(degree,1)) @ clean_graph @ onehot
    return np.column_stack([np.ones(len(obs)),onehot.toarray(),composition.toarray()])


def moments(x,y):
    return x.T@x,np.asarray(y.T@x).T,np.asarray(y.sum(axis=0)).ravel(),float(y.multiply(y).sum())


def main():
    output = Path("outputs/phase2_baselines");output.mkdir(exist_ok=True)
    with h5py.File("data/processed/phase2_input.h5","r") as handle:
        obs = ad.io.read_elem(handle["obs"])
        genes = ad.io.read_elem(handle["genes_all"]).astype(str)
        loci = ad.io.read_elem(handle["loci"]).astype(str)
        graph = ad.io.read_elem(handle["graph"])
        counts = ad.io.read_elem(handle["counts_all"])
        x_union = ad.io.read_elem(handle["lognorm"])
        union_idx = ad.io.read_elem(handle["full_gene_indices"])
    library = obs.phase2_full_library.to_numpy()
    y = sparse.diags(10000/np.maximum(library,1)) @ counts
    y.data = np.log1p(y.data)
    linear_union = x_union.copy();linear_union.data=np.expm1(linear_union.data)
    targets = np.array([g for g in loci if g!="safe_harbour_ntc"])
    target_idx = pd.Index(genes).get_indexer(targets)
    assert (target_idx>=0).all()
    types = np.array(sorted(obs.cell_type.astype(str).unique()))
    clean,mouse,celltypes = obs.is_clean_control.to_numpy(),obs.mouse_id.astype(str).to_numpy(),obs.cell_type.astype(str).to_numpy()
    alphas = np.array([0.1,1.,10.,100.])
    summaries=[]
    for heldout in sorted(np.unique(mouse)):
        train,val = np.flatnonzero(clean&(mouse!=heldout)),np.flatnonzero(clean&(mouse==heldout))
        assert not obs.is_targeting_guide.iloc[train].any()
        x = design(obs,graph,clean,types)
        gram,cross,_,_ = moments(x[train],y[train])
        vg,vc,vy,vss = moments(x[val],y[val])
        mean = np.asarray(y[train].mean(axis=0)).ravel()
        global_sse = vss-2*mean@vy+len(val)*(mean@mean)
        ncem_fits=[]
        for alpha in alphas:
            penalty=np.eye(x.shape[1])*alpha;penalty[0,0]=0
            beta=np.linalg.solve(gram+penalty,cross)
            sse=vss-2*np.sum(beta*vc)+np.sum(beta*(vg@beta))
            ncem_fits.append((sse,beta))
        best=int(np.argmin([p[0] for p in ncem_fits]))
        ncem=ncem_fits[best][1]
        type_means=np.zeros((len(types),len(genes)),np.float32)
        betas=np.zeros((len(alphas),len(types),len(targets),len(genes)),np.float32)
        cis_sse=np.zeros(len(alphas))
        q01=np.quantile(y[train][:,target_idx].toarray(),0.01,axis=0)
        for t,subtype in enumerate(types):
            tr=train[celltypes[train]==subtype];va=val[celltypes[val]==subtype]
            if len(tr)==0:
                type_means[t]=mean
                continue
            yt=y[tr];xt=yt[:,target_idx].toarray().astype(float)
            mu=np.asarray(yt.mean(axis=0)).ravel();mx=xt.mean(axis=0)
            type_means[t]=mu
            cov=np.asarray(yt.T@xt).T-xt.sum(axis=0)[:,None]*mu
            variance=(xt*xt).sum(axis=0)-len(tr)*mx*mx
            if len(va):
                yv=y[va];xv=yv[:,target_idx].toarray().astype(float)
                sy=np.asarray(yv.sum(axis=0)).ravel()
                xy=np.asarray(yv.T@xv).T-mx[:,None]*sy-mu[None,:]*(xv.sum(axis=0)-len(va)*mx)[:,None]
                xx=(xv*xv).sum(axis=0)-2*mx*xv.sum(axis=0)+len(va)*mx*mx
                base=float(yv.multiply(yv).sum())-2*mu@sy+len(va)*(mu@mu)
            for a,alpha in enumerate(alphas):
                beta=cov/(variance[:,None]+alpha)
                betas[a,t]=beta
                if len(va):
                    cis_sse[a]+=len(targets)*base-2*np.sum(beta*xy)+np.sum(beta*beta*xx[:,None])
        cis_best=int(np.argmin(cis_sse))
        denoiser=np.load(f"outputs/denoisers/{heldout}.npz")
        assert np.array_equal(denoiser["train_rows"],train)
        embeddings=denoiser["train_embeddings"]
        donor_profiles,donor_types,donor_sizes=[],[],[]
        for subtype in types:
            local=np.flatnonzero(celltypes[train]==subtype)
            if not len(local):continue
            k=min(16,max(1,len(local)//100))
            clustering=MiniBatchKMeans(n_clusters=k,batch_size=1024,max_iter=50,n_init=3,random_state=42).fit(embeddings[local])
            for cluster in range(k):
                selected=train[local[clustering.labels_==cluster]]
                if not len(selected):continue
                donor_profiles.append(np.asarray(linear_union[selected].mean(axis=0)).ravel())
                donor_types.append(subtype);donor_sizes.append(len(selected))
        np.savez_compressed(output/f"{heldout}.npz",global_mean=mean,type_means=type_means,types=types,
            cis_beta=betas[cis_best],cis_alpha=alphas[cis_best],ncem_beta=ncem,ncem_alpha=alphas[best],
            targets=targets,target_gene_indices=target_idx,q01_lognorm=q01,
            donor_profiles=np.asarray(donor_profiles,np.float32),donor_types=np.asarray(donor_types,str),donor_sizes=donor_sizes,
            union_gene_indices=union_idx,train_rows=train,val_rows=val)
        total_ss=vss-float(vy@vy)/len(val)
        summary={"heldout_mouse":heldout,"train_nodes":len(train),"val_nodes":len(val),"ncem_alpha":float(alphas[best]),
            "cis_alpha":float(alphas[cis_best]),"val_global_r2":1-global_sse/total_ss,
            "val_ncem_r2":1-float(ncem_fits[best][0])/total_ss,"n_donor_clusters":len(donor_profiles),
            "train_targeting_guide_cells":int(obs.is_targeting_guide.iloc[train].sum())}
        summaries.append(summary);print(json.dumps(summary),flush=True)
        assert summary["val_ncem_r2"]>summary["val_global_r2"],"NCEM did not beat global mean on unperturbed validation reconstruction"
    report={"task":"T04","status":"fitted","folds":summaries,"fit_scope":"train_ctrl only in each animal-blocked rotation; alpha selected using val_ctrl unperturbed reconstruction only",
        "constant_baselines":"global/type means and unchanged NCEM composition imply zero response to RNA-only interventions",
        "linear_cis_operator":"within-receiver-subtype observational covariance slope transferred using the focal sender target-gene dose; no spatial response labels",
        "type_swap":"nearest train-only subtype cluster with lower target expression, Euclidean distance excluding the target; no-op if no lower-target donor exists",
        "systema_pan_centroid":"explicit test-derived diagnostic null; common pan-guide vector cancels under the mandated centering"}
    Path("outputs/t04_baseline_fit_audit.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":main()
