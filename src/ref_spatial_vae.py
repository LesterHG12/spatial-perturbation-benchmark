"""Independent dual-encoder reference VAE with a one-hop mean spatial branch."""
import torch
from torch import nn
from torch_geometric.nn import MeanAggregation


class GaussianEncoder(nn.Module):
    def __init__(self, n_features, n_latent):
        super().__init__()
        self.hidden = nn.Sequential(
            nn.Linear(n_features, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Dropout(0.1), nn.Linear(128, 128), nn.SiLU(),
        )
        self.posterior = nn.Linear(128, 2 * n_latent)

    def forward(self, inputs):
        mean, logvar = self.posterior(self.hidden(inputs)).chunk(2, dim=-1)
        var = logvar.clamp(-12, 8).exp()
        sample = mean + var.sqrt() * torch.randn_like(mean) if self.training else mean
        return sample, mean, var


class RefSpatialVAE(nn.Module):
    kind = "refspatialvae"

    def __init__(self, n_features, n_genes, n_domains, macro_dim=0):
        super().__init__()
        self.z_encoder = GaussianEncoder(n_features, 32)
        self.s_encoder = GaussianEncoder(n_features, 16)
        self.mean = MeanAggregation()
        self.macro_dim = macro_dim
        self.decoder = nn.Sequential(
            nn.Linear(48 + macro_dim, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, n_genes),
        )
        self.log_dispersion = nn.Parameter(torch.zeros(n_genes))
        self.discriminator = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, n_domains))
        self.s_classifier = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, n_domains))

    def encode(self, counts, neighbor_lognorm, edge_index=None):
        """Use frozen neighbor means, or compute the same means from PyG edges."""
        if edge_index is not None:
            sender, receiver = edge_index
            neighbor_lognorm = self.mean(
                neighbor_lognorm[sender], index=receiver, dim_size=len(counts),
            )
        z, qzm, qzv = self.z_encoder(torch.log1p(counts))
        s, qsm, qsv = self.s_encoder(neighbor_lognorm)
        return {"z": z, "qzm": qzm, "qzv": qzv, "s": s, "qsm": qsm, "qsv": qsv}

    def decode(self, outputs, library, deterministic=False, macro=None):
        names = ("qzm", "qsm") if deterministic else ("z", "s")
        inputs = [outputs[name] for name in names]
        if self.macro_dim:
            if macro is None or macro.shape != (len(library), self.macro_dim):
                raise ValueError("Expected one macro basis row per decoder row")
            inputs.append(macro)
        rate = self.decoder(torch.cat(inputs, dim=-1)).float().softmax(dim=-1)
        return {
            "px_rate": rate * library.float().clamp_min(1)[:, None],
            "px_r": self.log_dispersion.clamp(-12, 12).exp(),
        }

    def predict_counterfactual(self, counts, neighbor_lognorm, library, edge_index=None):
        outputs = self.encode(counts, neighbor_lognorm, edge_index)
        decoded = self.decode(outputs, library, deterministic=True)
        return decoded["px_rate"] / library.float().clamp_min(1)[:, None] * 10000, outputs


def ref_vae_loss(model, outputs, decoded, target, kl_weight):
    """Full-gene negative binomial with a diagonal Gaussian KL on each branch."""
    mu = decoded["px_rate"].clamp_min(1e-8)
    theta = decoded["px_r"]
    likelihood = torch.distributions.NegativeBinomial(
        total_count=theta, logits=mu.log() - theta.log(), validate_args=False,
    )
    reconstruction = -likelihood.log_prob(target).sum(dim=-1).mean()
    kl = sum(
        0.5 * (outputs[mean].square() + outputs[var] - outputs[var].log() - 1).sum(dim=-1).mean()
        for mean, var in (("qzm", "qzv"), ("qsm", "qsv"))
    )
    return reconstruction + kl_weight * kl, reconstruction, kl
