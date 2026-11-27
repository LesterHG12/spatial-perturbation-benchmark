"""Shared frozen data, clean graph batches and budget-aware GPU runtime."""
import os
os.environ.setdefault("OMP_NUM_THREADS","8")
os.environ.setdefault("OPENBLAS_NUM_THREADS","8")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import json
import random
import time
from pathlib import Path
import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from src.phase2_graphs import batch_graphs


def seed_all():
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.set_num_threads(8)


def deadline_check():
    limit=float(os.environ.get("PHASE2_DEADLINE_UNIX","inf"))
    if time.time()>limit:raise TimeoutError("Phase 2 software budget deadline reached")


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+"\n")
    temporary.replace(path)


class FrozenData:
    def __init__(self,heldout,device="cuda",training=True,sparse_targets=False):
        seed_all();deadline_check()
        assert device=="cuda" and torch.cuda.is_available(),"GPU-bound Phase 2 runs only on the authorized Prime pod"
        self.device=torch.device(device);self.heldout=heldout
        with h5py.File("data/processed/phase2_input.h5","r") as source:
            self.obs=ad.io.read_elem(source["obs"])
            self.genes=ad.io.read_elem(source["genes_all"]).astype(str)
            self.union_indices=ad.io.read_elem(source["full_gene_indices"])
            self.features=source["fold_features/"+heldout][:]
            self.full_indices=self.union_indices[self.features]
            self.graph=ad.io.read_elem(source["graph"]).tocsr()
            counts=ad.io.read_elem(source["counts_all"]) if training else ad.io.read_elem(source["counts"])[:,self.features]
            x=ad.io.read_elem(source["lognorm"])[:,self.features].toarray().astype(np.float32)
        assert counts.data.max()<32768
        if training and sparse_targets:
            self.counts=counts.astype(np.int16).tocsr()
            features=self.counts[:,self.full_indices].astype(np.float32).toarray()
            self.count_features=torch.from_numpy(features).to(self.device)
            del features
        else:
            dense=counts.astype(np.int16 if training else np.float32).toarray()
            if training:
                self.counts=torch.from_numpy(dense)
                self.count_features=torch.from_numpy(dense[:,self.full_indices].astype(np.float32)).to(self.device)
            else:
                self.counts=None
                self.count_features=torch.from_numpy(dense).to(self.device)
            del dense
        del counts
        self.x=torch.from_numpy(x).to(self.device);del x
        self.library=torch.as_tensor(self.obs.phase2_full_library.to_numpy(),device=self.device)
        self.clean=self.obs.is_clean_control.to_numpy() & self.obs.analysis_eligible.to_numpy()
        mouse=self.obs.mouse_id.astype(str).to_numpy()
        self.train=np.flatnonzero(self.clean&(mouse!=heldout));self.val=np.flatnonzero(self.clean&(mouse==heldout))
        assert not self.obs.is_targeting_guide.iloc[self.train].any()
        assert (self.obs.min_dist_to_targeting_cell_um.iloc[self.train]>80).all()
        assert set(mouse[self.train]).isdisjoint(set(mouse[self.val]))
        # No cross-animal/section edges exist in T01. Thus an all-clean sparse
        # mean has exactly the same training/validation neighborhoods as each
        # induced fold subgraph, without allowing validation context into train.
        coo=self.graph.tocoo()
        assert (mouse[coo.row]==mouse[coo.col]).all()
        keep=self.clean[coo.row]&self.clean[coo.col]
        degree=np.bincount(coo.row[keep],minlength=len(self.obs))
        edge=torch.as_tensor(np.vstack([coo.row[keep],coo.col[keep]]),dtype=torch.long,device=self.device)
        values=torch.as_tensor(1/np.maximum(degree[coo.row[keep]],1),dtype=torch.float32,device=self.device)
        self.clean_mean=torch.sparse.mm(torch.sparse_coo_tensor(edge,values,self.graph.shape).coalesce(),self.x) if training else None
        self.domain_names=np.array(sorted((self.obs.cell_type.astype(str)+"|"+self.obs.anatomical_region.astype(str)).unique()))
        self.domains=pd.Index(self.domain_names).get_indexer(self.obs.cell_type.astype(str)+"|"+self.obs.anatomical_region.astype(str))

    def target_counts(self,ids):
        if sparse.issparse(self.counts):
            rows=self.counts[ids.cpu().numpy()].toarray()
            return torch.from_numpy(rows).to(self.device,dtype=torch.float32)
        return self.counts[ids.cpu()].to(self.device,dtype=torch.float32)

    def load_pack(self,role):
        saved=np.load(f"data/processed/phase2_graphs/{self.heldout}_{role}.npz")
        pack={key:saved[key] for key in saved.files}
        roots=self.train if role=="train" else self.val
        assert np.array_equal(pack["roots"],roots)
        allowed=np.zeros(len(self.obs),bool);allowed[roots]=True
        assert allowed[pack["nodes"]].all(),"Graph touches held-out or exposed cells"
        return pack

    def graph_batch(self,pack,rows,seed_first=False):
        values=batch_graphs(pack["node_ptr"],pack["edge_ptr"],pack["nodes"],pack["src"],pack["dst"],np.asarray(rows,np.int64))
        nodes,edge,batch,roots=[torch.as_tensor(v,device=self.device) for v in values]
        if seed_first:
            keep=torch.ones(len(nodes),dtype=torch.bool,device=self.device);keep[roots]=False
            order=torch.cat([roots,torch.arange(len(nodes),device=self.device)[keep]])
            reverse=torch.empty_like(order);reverse[order]=torch.arange(len(order),device=self.device)
            nodes,edge,batch,roots=nodes[order],reverse[edge],batch[order],torch.arange(len(roots),device=self.device)
        return nodes,edge,batch,roots

    def forward(self,model,pack,rows,deterministic=False):
        ids=torch.as_tensor(pack["roots"][rows],device=self.device,dtype=torch.long)
        if model.kind in {"cellina_mlp","refspatialvae"}:
            outputs=model.encode(self.count_features[ids],self.clean_mean[ids])
            decoded=model.decode(outputs,self.library[ids],deterministic)
            return ids,outputs,decoded
        nodes,edge,batch,roots=self.graph_batch(pack,rows,model.kind=="cellina_gat")
        if model.kind=="spatialprop":
            prediction=model.spatialprop_forward(self.x[nodes].index_fill(0,roots,0),edge,batch,roots)
            return ids,None,prediction
        outputs=model.encode(self.count_features[nodes],torch.expm1(self.x[nodes]),edge,len(ids))
        decoded=model.decode(outputs,self.library[ids],deterministic)
        return ids,outputs,decoded
