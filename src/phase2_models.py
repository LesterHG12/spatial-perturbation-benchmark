"""Native Cellina/SpatialProp modules with common, explicit input/output dimensions."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"external/cellina/src"),str(ROOT/"external/spatial-prop/src")]
import numpy as np
import torch
from torch import nn


class NativeSpatialModel(nn.Module):
    def __init__(self,kind,n_features,n_genes,n_domains):
        super().__init__()
        self.kind,self.n_features,self.n_genes=kind,n_features,n_genes
        if kind=="spatialprop":
            from spatial_gnn.models.gnn_model import GNN
            self.module=GNN(hidden_channels=128,input_dim=n_features,output_dim=n_genes,num_layers=2,method="GIN",pool="center")
            # The upstream constructor resets its seed to 444; record that explicitly.
            self.native_initialization_seed=444
            return
        from scvi.nn import Encoder,DecoderSCVI
        from scvi.module._classifier import Classifier
        config=dict(n_input=n_genes,library_log_means=np.zeros((1,1),np.float32),library_log_vars=np.ones((1,1),np.float32),
                    n_hidden=128,n_latent=32,n_layers=2,gene_likelihood="nb",discriminator_lambda=0.,classifier_lambda=0.)
        if kind=="cellina_mlp":
            from cellina._cellina_module import CellinaModule
            self.module=CellinaModule(n_spatial_input=n_features,**config)
            self.module.s_encoder=Encoder(n_features,16,n_layers=2,n_hidden=128,dropout_rate=0.1,use_batch_norm=True,use_layer_norm=False)
        elif kind=="cellina_gat":
            from cellina._cellina_gcn_module import CellinaGCNModule
            from cellina._spatial_encoder import GraphEncoder
            self.module=CellinaGCNModule(convolution_type="gat",**config)
            self.module.s_encoder=GraphEncoder(n_features,16,n_layers=2,n_hidden=128,dropout_rate=0.1,use_batch_norm=False,convolution_type="gat")
        else:raise ValueError(kind)
        self.module.z_encoder=Encoder(n_features,32,n_layers=2,n_hidden=128,dropout_rate=0.1,use_batch_norm=True,use_layer_norm=False)
        self.module.decoder=DecoderSCVI(48,n_genes,n_layers=2,n_hidden=128,inject_covariates=True,use_batch_norm=True,use_layer_norm=False)
        self.discriminator=Classifier(n_input=32,n_labels=n_domains,n_hidden=32,n_layers=2,logits=True)
        self.s_classifier=Classifier(n_input=16,n_labels=n_domains,n_hidden=32,n_layers=2,logits=True)
        self.native_initialization_seed=42

    def encode(self,counts,spatial,edge_index=None,batch_size=None):
        zeros=torch.zeros((len(counts),1),dtype=torch.long,device=counts.device)
        if self.kind=="cellina_mlp":
            return self.module.inference(counts,spatial,zeros)
        return self.module.inference(counts,zeros,edge_index,batch_size,x_spatial=spatial)

    def decode(self,outputs,library,deterministic=False):
        z,s=(outputs["qzm"],outputs["qsm"]) if deterministic else (outputs["z"],outputs["s"])
        zeros=torch.zeros((len(z),1),dtype=torch.long,device=z.device)
        return self.module.generative(torch.cat([z,s],dim=-1),torch.log(library.clamp_min(1)).unsqueeze(1),zeros)

    def predict_counterfactual(self,counts,spatial,library,edge_index=None,batch_size=None):
        output=self.encode(counts,spatial,edge_index,batch_size)
        decoded=self.decode(output,library,deterministic=True)
        return decoded["px_rate"].float()/library[:,None].clamp_min(1)*10000,output

    def spatialprop_forward(self,lognorm,edge_index,batch,root_positions):
        # Native GIN accepts adj_t in CSR form and fuses A @ X instead of
        # materializing E-by-F messages (25 GiB at the prescribed batch size).
        # FP32 also avoids unsupported BF16 sparse kernels in the pinned stack.
        center=torch.zeros(len(root_positions),dtype=torch.long,device=lognorm.device)
        values=torch.ones(edge_index.shape[1],dtype=torch.float32,device=lognorm.device)
        adjacency=torch.sparse_coo_tensor(edge_index.flip(0),values,(len(lognorm),len(lognorm))).coalesce().to_sparse_csr()
        with torch.autocast(lognorm.device.type,enabled=False):
            return self.module(lognorm.float(),adjacency,batch,center_cell_idx=center)


def vae_loss(model,outputs,decoded,target,kl_weight):
    from scvi.distributions import NegativeBinomial
    reconstruction=-NegativeBinomial(mu=decoded["px_rate"].float(),theta=decoded["px_r"].float()).log_prob(target.float()).sum(dim=-1).mean()
    kl=0
    for mean,var in [(outputs["qzm"],outputs["qzv"]),(outputs["qsm"],outputs["qsv"])]:
        kl=kl+0.5*(mean.float().square()+var.float()-var.float().log()-1).sum(dim=-1).mean()
    return reconstruction+kl_weight*kl,reconstruction,kl
