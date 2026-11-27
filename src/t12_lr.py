"""Train-control receptor gates and a cached-feature LR spatial adapter."""
import argparse
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.evaluate_t11 import choose_trial
from src.phase2_runtime import save_json
from src.phase4_metrics import OUT
from src.t11_cpu_data import CpuT11Data
from src.t11_models import MOUSE, T11Model, read_inputs, sha256, vanilla_source

RUN = Path("outputs/phase4_cpu_t11")
REF = Path("outputs/phase4_colab/refspatialvae_mouse2")
INPUTS = Path("t11_mouse2_inputs.npz")
PACK = Path("data/processed/phase2_graphs/evaluation.npz")
PAIR_COUNT = 128


def load_models(kind, data):
    macro, _, _ = read_inputs(INPUTS, data)
    base_path, base = vanilla_source(kind, REF)
    np.testing.assert_array_equal(base["full_gene_indices"], data.full_indices)
    trial, audit = choose_trial(RUN / kind)
    assert audit["identity"]["vanilla_sha256"] == sha256(base_path)
    assert audit["identity"]["input_sha256"] == sha256(INPUTS)
    saved = torch.load(trial / "best.pt", map_location="cpu", weights_only=False)
    assert saved["identity"] == audit["identity"] and saved["validation"] == audit["best"]
    models = {"vanilla": T11Model(base), "t11": T11Model(base, n_macro=macro.shape[1])}
    models["t11"].load_state_dict(saved["state_dict"], strict=True)
    for model in models.values():
        model.eval().requires_grad_(False)
    return models, macro, {"vanilla": sha256(base_path), "t11": sha256(trial / "best.pt")}


def positions(symbols, genes):
    parts = [value.split("_") for value in symbols]
    codes = np.full((len(parts), max(map(len, parts))), len(genes), dtype=int)
    for i, group in enumerate(parts):
        ids = genes.get_indexer(group)
        codes[i, :len(ids)] = ids
    return codes


def complexes(expression, codes):
    """Minimum measured subunit, with positive infinity for padding."""
    return torch.cat([expression, torch.full_like(expression[..., :1], torch.inf)], dim=-1)[..., codes].amin(-1)


class LRContext:
    def __init__(self, data):
        genes = pd.Index(data.genes[data.full_indices])
        self.types, self.type_ids = np.unique(data.obs.cell_type.astype(str), return_inverse=True)
        subtype = self.type_ids[data.train]
        x = data.x.matrix
        mean = np.stack([np.asarray(x[data.train[subtype == i]].mean(axis=0)).ravel()
                         for i in range(len(self.types))])
        with h5py.File("data/processed/phase3_input.h5", "r") as f:
            self.xy = f["xy_um"][:]
            self.lr_mask = f["lr_mask"][:][data.full_indices].astype(bool)
            receptor_mask = f["receptor_mask"][:][data.full_indices].astype(bool)
        reference = mean[:, receptor_mask]
        distance = np.mean((reference[:, None] - reference[None, :])**2, axis=-1)
        np.fill_diagonal(distance, np.inf)
        closest = distance.argsort(axis=1)[:, :3]
        smoothed = torch.from_numpy(.8 * mean + .2 * mean[closest].mean(1))
        pairs = pd.read_parquet("data/processed/mouse_lr_consensus.parquet").drop_duplicates(["ligand", "receptor"])
        ligands, receptors = positions(pairs.ligand, genes), positions(pairs.receptor, genes)
        supported = (ligands >= 0).all(1) & (receptors >= 0).all(1)
        pairs = pairs[supported].reset_index(drop=True)
        ligands, receptors = ligands[supported], receptors[supported]
        gate = torch.sigmoid((complexes(smoothed, receptors) - .1) / .15)
        gate_a = np.zeros_like(mean)
        gate_a[:, receptor_mask] = 1.
        for i, code in enumerate(ligands):
            columns = code[code < len(genes)]
            gate_a[:, columns] = np.maximum(gate_a[:, columns], gate[:, i, None].numpy())
        assert np.all(gate_a[:, ~self.lr_mask] == 0)
        reference = complexes(torch.from_numpy(mean), ligands)
        rank = torch.argsort((reference * gate).mean(0), descending=True, stable=True)
        chosen = rank[:PAIR_COUNT].numpy()
        self.pairs = pairs.iloc[chosen].reset_index(drop=True)
        self.ligands = ligands[chosen]
        self.gate = gate[:, chosen]
        self.channel_gate = torch.from_numpy(gate_a)
        self.supported_pairs = len(pairs)
        self.scale = (torch.expm1(reference[:, chosen]) * self.gate).mean(0).clamp_min(.05)

    def initial_lengths(self):
        import rdata

        info = rdata.read_rda("data/raw/priors/CellChatDB.mouse.rda")["CellChatDB.mouse"]["interaction"]
        contact = set(info.loc[info.annotation.eq("Cell-Cell Contact"), "ligand"])
        return torch.tensor([15. if any(g in contact for g in ligand.split("_")) else 50.
                             for ligand in self.pairs.ligand])

    def edge_terms(self, data, graph, receivers, focal=None, profile=None):
        """Precompute literal ligand abundance, receptor gates, and radial distance."""
        rows = graph[receivers].tocoo()
        root, sender = rows.row, rows.col
        if focal is None:
            focal = np.full(len(receivers), -1)
        else:
            # Evaluation graph contains only guide-negative neighbors before adding the focal sender.
            exists = np.asarray(data.graph[receivers, focal]).ravel() > 0
            root = np.r_[root, np.flatnonzero(exists)]
            sender = np.r_[sender, focal[exists]]
        distances = np.linalg.norm(self.xy[sender] - self.xy[receivers[root]], axis=1)
        expression = torch.expm1(data.x[sender])
        is_focal = sender == focal[root]
        if is_focal.any():
            expression[is_focal] = profile[root[is_focal]]
        abundance = complexes(expression, self.ligands)
        return (torch.as_tensor(root, dtype=torch.long), abundance,
                self.gate[self.type_ids[receivers[root]]],
                torch.as_tensor(distances, dtype=torch.float32))


class LRAdapter(nn.Module):
    def __init__(self, lengths, scale, mean, std):
        super().__init__()
        self.log_length = nn.Parameter(lengths.log())
        self.log_weight = nn.Parameter(torch.zeros(len(lengths)))
        self.linear = nn.Linear(len(lengths), len(mean))
        self.residual = nn.Linear(len(lengths), len(mean), bias=False)
        nn.init.zeros_(self.residual.weight)
        self.register_buffer("scale", scale)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, root, ligand, gate, distance, size):
        base = ligand * gate / self.scale
        length = self.log_length.exp().clamp(3, 150)
        signals = base * F.softplus(self.log_weight) * torch.exp(-distance[:, None] / length)
        aggregate = ligand.new_zeros((size, ligand.shape[1])).index_add_(0, root, signals)
        residual = ligand.new_zeros((size, ligand.shape[1])).index_add_(0, root, base)
        degree = torch.bincount(root, minlength=size).clamp_min(1)[:, None]
        qsm = self.linear(torch.asinh(aggregate / degree)) + self.residual(torch.asinh(residual / degree))
        return qsm * self.std + self.mean


def train(kind, examples=10000):
    started = perf_counter()
    data = CpuT11Data(MOUSE)
    lr = LRContext(data)
    models, _, digests = load_models(kind, data)
    model = models["t11"]
    batch_size = 128
    rng = np.random.default_rng(412)
    ids = rng.choice(data.train, examples, replace=False)
    graph = data.clean_mean.graph
    assert np.isin(graph[ids].indices, data.train).all()
    cached, targets = [], []
    with torch.no_grad():
        for chunk in np.array_split(ids, (len(ids) + batch_size - 1) // batch_size):
            cached.append(lr.edge_terms(data, graph, chunk))
            targets.append(model.base.encode(data.count_features[chunk], data.clean_mean[chunk])["qsm"])
    y = torch.cat(targets)
    mean, scale = y.mean(0), y.std(0).clamp_min(.005)
    initial = lr.initial_lengths()
    adapter = LRAdapter(initial, lr.scale, mean, scale)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=.005)
    history, fit_start = [], perf_counter()
    for epoch in range(3):
        error = []
        for b in rng.permutation(len(cached)):
            desired = targets[b]
            actual = adapter(*cached[b], len(desired))
            mse = ((actual - desired) / scale).square().mean()
            loss = mse + .01 * adapter.residual.weight.abs().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            error.append(mse.item())
        history.append({"epoch": epoch + 1, "normalized_mse": float(np.mean(error))})
        print(f"{kind} adapter epoch {epoch + 1}: MSE {history[-1]['normalized_mse']:.4f}", flush=True)
    OUT.mkdir(exist_ok=True)
    lengths = adapter.log_length.detach().exp().clamp(3,150)
    torch.save({"state_dict": adapter.state_dict(), "initial_lengths": initial, "checkpoint": digests["t11"],
                "pairs": lr.pairs[["ligand", "receptor"]].values.tolist()}, OUT / f"{kind}_adapter.pt")
    save_json(OUT / f"{kind}_adapter_audit.json", {
        "device": "cpu", "model": kind, "backbone": "t11", "train_examples": examples, "train_mice": ["GSM8449354", "GSM9659884"],
        "history": history, "paired_channels": len(lr.pairs), "fit_seconds": perf_counter() - fit_start,
        "wall_seconds": perf_counter() - started, "initial_contact_pairs": int((initial == 15).sum()),
        "learned_length_um_range": [float(lengths.min()), float(lengths.max())],
        "target": "train_ctrl frozen spatial posterior mean; z and decoder remain frozen",
        "residual": "L1-penalized receptor-gated LR channels", "checkpoint_sha256": digests["t11"],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["cellina_mlp", "refspatialvae"])
    args = parser.parse_args()
    train(args.model)
