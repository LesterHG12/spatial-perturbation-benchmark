"""Subtype-smoothed receptor gates and cached biophysical LR fitting for SPAC-seq."""
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from src.t12_lr import LRAdapter, PAIR_COUNT, complexes, positions


class SpacLR:
    def __init__(self, panel, masks):
        mean = np.stack([np.asarray(panel.lognorm[panel.train[panel.types[panel.train] == subtype]].mean(0)).ravel()
                         for subtype in panel.domain_names])
        receptor = masks["receptor_mask"]
        direction = mean[:, receptor]
        distance = np.mean((direction[:, None] - direction[None, :])**2, axis=-1)
        np.fill_diagonal(distance, np.inf)
        nearest = distance.argsort(axis=1, kind="stable")[:, :3]
        smooth = torch.as_tensor(.8 * mean + .2 * mean[nearest].mean(1))
        genes = pd.Index(panel.genes)
        pairs = pd.read_parquet("data/processed/mouse_lr_consensus.parquet").drop_duplicates(["ligand", "receptor"])
        ligand, receive = positions(pairs.ligand, genes), positions(pairs.receptor, genes)
        retain = (ligand >= 0).all(1) & (receive >= 0).all(1)
        ligand, receive = ligand[retain], receive[retain]
        pairs = pairs[retain].reset_index(drop=True)
        gate = torch.sigmoid((complexes(smooth, receive) - .1) / .15)
        self.gate = np.zeros_like(mean)
        self.gate[:, receptor] = 1.
        for column, code in enumerate(ligand):
            genes_in_complex = code[code < len(genes)]
            self.gate[:, genes_in_complex] = np.maximum(self.gate[:, genes_in_complex], gate[:, column, None].numpy())
        if self.gate[:, ~masks["lr_mask"]].any():
            raise ValueError("Mask channels fall outside the pinned LR gene set")
        source = complexes(torch.expm1(torch.from_numpy(mean)), ligand)
        rank = (source * gate).mean(0).argsort(descending=True, stable=True)[:PAIR_COUNT].numpy()
        self.pairs = pairs.iloc[rank].reset_index(drop=True)
        self.n_supported = len(pairs)
        self.pair_gate = gate[:, rank].to(panel.device)
        self.scale = (source[:, rank] * gate[:, rank]).mean(0).clamp_min(.05).to(panel.device)
        active = ligand[rank]
        self.columns = np.unique(active[active < len(genes)])
        self.codes = np.searchsorted(self.columns, active)
        self.channel_gate = torch.as_tensor(self.gate, device=panel.device)

    def initial_lengths(self, device):
        import rdata

        info = rdata.read_rda("data/raw/priors/CellChatDB.mouse.rda")["CellChatDB.mouse"]["interaction"]
        contact = set(info.loc[info.annotation.eq("Cell-Cell Contact"), "ligand"])
        return torch.tensor([15. if any(g in contact for g in ligand.split("_")) else 50.
                             for ligand in self.pairs.ligand], device=device)

    def terms(self, context, rows, xy):
        graph = context.graph[rows].tocoo()
        root, sender = graph.row, graph.col
        panel = context.panel
        if context.focal is not None:
            link = context.linked[rows]
            root = np.r_[root, np.flatnonzero(link)]
            sender = np.r_[sender, context.focal[rows][link]]
            focal_start = graph.nnz
        else:
            focal_start = len(sender)
        receiver = context.roots[rows][root]
        if (panel.domains[receiver] < 0).any():
            raise ValueError("Receiver subtype for LR gating was absent in clean training")
        distance = np.linalg.norm(xy[sender] - xy[receiver], axis=1)
        sparse_values = panel.lognorm[sender[:focal_start]][:, self.columns]
        abundance = complexes(torch.expm1(panel.tensor(sparse_values, np.arange(focal_start))), self.codes)
        return (torch.as_tensor(root, dtype=torch.long, device=panel.device), abundance,
                self.pair_gate[panel.domains[receiver]], torch.as_tensor(distance, dtype=torch.float32, device=panel.device),
                root[focal_start:])

    def substitute(self, terms, profile):
        root, other, gate, distances, edited = terms
        focal = complexes(torch.expm1(profile[edited][:, self.columns]), self.codes)
        return root, torch.cat((other, focal)), gate, distances


def fit_lr(context, lr, xy, spatial, epochs=3):
    start = perf_counter()
    if context.focal is not None or not np.isin(context.roots, context.panel.train).all():
        raise ValueError("LR fitting requires clean training receiver roots")
    if not np.isin(context.graph.indices, context.panel.train).all():
        raise ValueError("LR fitting requires clean training senders")
    chunks = np.array_split(np.arange(len(spatial)), (len(spatial) + 127) // 128)
    cached = [lr.terms(context, idx, xy)[:4] for idx in chunks]
    mean, std = spatial.mean(0), spatial.std(0).clamp_min(.005)
    lengths = lr.initial_lengths(spatial.device)
    adapter = LRAdapter(lengths, lr.scale, mean, std).to(spatial.device)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=.005)
    rng = np.random.default_rng(412)
    history = []
    for epoch in range(epochs):
        errors = []
        for index in rng.permutation(len(chunks)):
            truth = spatial[chunks[index]]
            prediction = adapter(*cached[index], len(truth))
            mse = ((prediction - truth) / std).square().mean()
            objective = mse + .01 * adapter.residual.weight.abs().mean()
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
            errors.append(float(mse.detach()))
        history.append({"epoch": epoch + 1, "normalized_mse": float(np.mean(errors))})
        print(f"T12b epoch {epoch + 1}, training MSE {history[-1]['normalized_mse']:.4f}", flush=True)
    learned = adapter.log_length.detach().exp().clamp(3, 150)
    audit = {"epochs": history, "n_training_examples": len(spatial), "pairs": len(lr.pairs),
             "learned_length_um_range": [float(learned.min()), float(learned.max())],
             "wall_seconds": perf_counter() - start}
    return adapter.eval().requires_grad_(False), audit
