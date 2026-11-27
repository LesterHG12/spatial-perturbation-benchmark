"""Shared T11 model adapter, frozen inputs and loss terms."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from torch import nn

from src.phase2_models import NativeSpatialModel
from src.prepare_t11_inputs import MOUSE, obs_digest
from src.ref_spatial_vae import RefSpatialVAE, ref_vae_loss

MODELS = ("cellina_mlp", "cellina_gat", "refspatialvae")
PENALTIES = (0.1, 1.0, 5.0)
TWIN_WEIGHT = 0.5


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_inputs(path, data):
    with np.load(path, allow_pickle=False) as packet:
        np.testing.assert_array_equal(packet["train"], data.train)
        np.testing.assert_array_equal(packet["val"], data.val)
        np.testing.assert_array_equal(packet["feature_indices"], data.full_indices)
        assert packet["obs_sha256"].item() == obs_digest(data.obs)
        macro, mate, coef = (packet[name] for name in ("macro", "mate", "residual_coef"))
    assert macro.shape == (len(data.obs), 32)
    assert coef.shape == (32, len(data.features)) and mate.shape == (len(data.obs),)
    assert np.isfinite(macro).all() and np.isfinite(coef).all()
    allowed = np.zeros(len(mate), dtype=bool)
    allowed[data.train] = True
    assert (mate[~allowed] == -1).all()
    first = np.flatnonzero(mate >= 0)
    second = mate[first]
    assert len(first) and allowed[second].all() and (first != second).all()
    for column in ("cell_type", "section_id", "mouse_id"):
        values = data.obs[column].astype(str).to_numpy()
        assert (values[first] == values[second]).all()
    return torch.as_tensor(macro, device=data.device), mate, torch.as_tensor(coef, device=data.device)


def expanded(layer, n_macro):
    """Append macro inputs with zero weights, preserving the vanilla prediction."""
    assert isinstance(layer, nn.Linear) and layer.in_features == 48
    result = nn.Linear(48 + n_macro, layer.out_features, bias=layer.bias is not None)
    with torch.no_grad():
        result.weight.zero_()
        result.weight[:, :48].copy_(layer.weight)
        if layer.bias is not None:
            result.bias.copy_(layer.bias)
    return result


class T11Model(nn.Module):
    def __init__(self, vanilla_checkpoint, n_macro=0):
        super().__init__()
        self.kind = vanilla_checkpoint["kind"]
        self.n_macro = n_macro
        self.n_genes = vanilla_checkpoint["n_genes"]
        feature_count, domain_count = vanilla_checkpoint["n_features"], vanilla_checkpoint["n_domains"]
        if self.kind == "refspatialvae":
            self.base = RefSpatialVAE(feature_count, self.n_genes, domain_count)
        else:
            assert self.kind in MODELS
            self.base = NativeSpatialModel(self.kind, feature_count, self.n_genes, domain_count)
        self.base.load_state_dict(vanilla_checkpoint["state_dict"], strict=True)
        if n_macro:
            if self.kind == "refspatialvae":
                self.base.decoder[0] = expanded(self.base.decoder[0], n_macro)
                self.base.macro_dim = n_macro
            else:
                native_layers = self.base.module.decoder.px_decoder.fc_layers[0]
                native_layers[0] = expanded(native_layers[0], n_macro)
            self.twin_head = nn.Linear(16, feature_count, bias=False)

    def decode(self, latent, library, macro, deterministic):
        if not self.n_macro:
            return self.base.decode(latent, library, deterministic)
        if self.kind == "refspatialvae":
            return self.base.decode(latent, library, deterministic, macro)
        z, s = (latent["qzm"], latent["qsm"]) if deterministic else (latent["z"], latent["s"])
        batch = torch.zeros((len(z), 1), device=z.device, dtype=torch.long)
        return self.base.module.generative(
            torch.cat((z, s, macro), dim=1), library.clamp_min(1).log()[:, None], batch,
        )

    def readout(self, latent, library, macro):
        decoded = self.decode(latent, library, macro, deterministic=True)
        return decoded["px_rate"].float() / library.float().clamp_min(1)[:, None] * 10000.


def encode_control(model, data, cells, pack=None, graph_rows=None):
    if model.kind != "cellina_gat":
        return model.base.encode(data.count_features[cells], data.clean_mean[cells])
    nodes, edges, _, _ = data.graph_batch(pack, graph_rows, seed_first=True)
    return model.base.encode(data.count_features[nodes], torch.expm1(data.x[nodes]), edges, len(cells))


def orthogonality(spatial, macro):
    centered_spatial = spatial - spatial.mean(0)
    centered_macro = macro - macro.mean(0)
    return ((centered_spatial.T @ centered_macro) / len(spatial)).square().sum()


def loss_nb(model, latent, decoded, target):
    return ref_vae_loss(model, latent, decoded, target, 1.)


def vanilla_source(model_name, reference_dir):
    if model_name == "refspatialvae":
        path = reference_dir / f"refspatialvae_{MOUSE}.pt"
        audit = json.loads((reference_dir / "training_audit.json").read_text())
        assert audit["status"] == "passed" and audit["validation"]["val_recon_pearson"] >= 0.85
    else:
        path = Path("outputs/phase2_checkpoints") / f"{model_name}_{MOUSE}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    assert checkpoint["kind"] == model_name and checkpoint["heldout"] == MOUSE
    if model_name == "refspatialvae":
        assert checkpoint["run_id"] == audit["run_id"] and checkpoint["epoch"] == audit["best_epoch"]
    return path, checkpoint


def trial_name(penalty):
    return f"lambda_{penalty:g}"
