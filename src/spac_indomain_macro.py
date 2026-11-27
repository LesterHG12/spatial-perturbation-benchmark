"""Graph-Laplacian field and train-only macro conditioning for SPAC-seq."""
from time import perf_counter

import numpy as np
import torch
from scipy import linalg, sparse
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F

from src.t11_models import PENALTIES, TWIN_WEIGHT, orthogonality


def field_basis(xy, cell_type, graph, n_subtypes, landmarks=384):
    """Project composition anchors onto the low-frequency Galerkin graph modes."""
    composition = []
    for radius in (75., 150.):
        counts = np.zeros((len(xy), n_subtypes), dtype=np.float32)
        for subtype in np.unique(cell_type):
            if subtype >= 0:
                counts[:, subtype] = cKDTree(xy[cell_type == subtype]).query_ball_point(
                    xy, radius, return_length=True, workers=4)
        composition.append(counts / np.maximum(counts.sum(1, keepdims=True), 1.))
    anchor = np.concatenate(composition, axis=1)
    indices = np.random.default_rng(4172).choice(len(xy), min(landmarks, len(xy)), replace=False)
    landmark_xy = xy[np.sort(indices)]
    groups = np.empty(len(xy), dtype=np.int32)
    for start in range(0, len(xy), 1024):
        rows = slice(start, start + 1024)
        distances = cdist(xy[rows], landmark_xy, "sqeuclidean")
        groups[rows] = distances.round(6).argmin(1)
    n_groups = len(indices)
    adjacency = graph.maximum(graph.T).tocoo()
    squared_length = np.square(xy[adjacency.row] - xy[adjacency.col]).sum(1)
    adjacency.data = np.exp(-squared_length / (2 * 100.**2))
    degree = np.bincount(adjacency.row, weights=adjacency.data, minlength=len(xy))
    coarsened = np.zeros((n_groups, n_groups), dtype=np.float64)
    np.add.at(coarsened, (groups[adjacency.row], groups[adjacency.col]), adjacency.data)
    group_degree = coarsened.sum(1)
    scale = np.sqrt(group_degree)
    inverse = np.divide(1., scale, out=np.zeros_like(scale), where=scale > 0)
    normalized = coarsened * np.outer(inverse, inverse)
    values, vectors = linalg.eigh(np.diag((group_degree > 0).astype(float)) - normalized)
    use = np.flatnonzero(values > 1e-9)[:16]
    if len(use) != 16:
        raise ValueError("SPAC-seq macro graph lacks 16 nontrivial coarse spectral modes")
    anchors_by_group = np.zeros((n_groups, anchor.shape[1]))
    np.add.at(anchors_by_group, groups, (anchor - anchor.mean(0)) * degree[:, None])
    vectors = vectors[:, use]
    projection = vectors @ (vectors.T @ (anchors_by_group * inverse[:, None]))
    smooth = (projection * inverse[:, None])[groups]
    basis = np.column_stack([smooth, composition[-1]]).astype(np.float32)
    return basis, {"n_nodes": len(xy), "n_landmarks": n_groups, "spectral_modes": values[use].tolist(),
                   "n_directed_edges": graph.nnz}


def build_basis(panel, xy):
    n = len(panel.domain_names)
    values = np.zeros((len(xy), 3 * n), dtype=np.float32)
    audit = {}
    for mouse in np.unique(panel.mice):
        role = panel.negative if mouse == panel.heldout else panel.clean
        nodes = np.flatnonzero((panel.mice == mouse) & role)
        if mouse != panel.heldout and not np.isin(nodes, panel.train).all():
            raise ValueError("Macro training graph touches excluded cells")
        values[nodes], audit[mouse] = field_basis(xy[nodes], panel.domains[nodes], panel.graph[nodes][:, nodes], n)
        print(f"T11 field: {mouse}, {len(nodes):,} eligible nodes", flush=True)
    mean = values[panel.train].mean(0)
    sd = values[panel.train].std(0).clip(.01)
    return torch.as_tensor(((values - mean) / sd).clip(-10, 10), device=panel.device), audit


class MacroHead(nn.Module):
    """Adapt spatial latents and condition the existing decoder on a basal field."""
    def __init__(self, n_macro):
        super().__init__()
        self.context = nn.Linear(n_macro, 32, bias=False)
        self.spatial_mean = nn.Linear(n_macro, 16, bias=False)
        self.spatial_gate = nn.Linear(n_macro, 16, bias=False)
        for layer in (self.context, self.spatial_mean, self.spatial_gate):
            nn.init.zeros_(layer.weight)

    def spatial(self, s, macro):
        return (s - self.spatial_mean(macro)) * (1 + .5 * self.spatial_gate(macro).tanh())

    def decode(self, model, z, s, macro, library):
        return model.decode({"qzm": z + self.context(macro), "qsm": self.spatial(s, macro)},
                            library, deterministic=True)


def local_twins(xy, mouse, types, ligand_abundance):
    mate = np.full(len(xy), -1, dtype=np.int64)
    for key in np.unique(np.column_stack((mouse, types)), axis=0):
        own = np.flatnonzero((mouse == key[0]) & (types == key[1]))
        neighbors = cKDTree(xy[own]).query_ball_point(xy[own], 150.)
        for row, near in enumerate(neighbors):
            nearby = own[near]
            nearby = nearby[nearby != own[row]]
            if len(nearby):
                biggest = np.argmax(np.abs(ligand_abundance[nearby] - ligand_abundance[own[row]]))
                if ligand_abundance[nearby[biggest]] != ligand_abundance[own[row]]:
                    mate[own[row]] = nearby[biggest]
    return mate


def reconstruction(model, head, batch, idx):
    z, s, macro, library, counts = (x[idx] for x in batch)
    decoded = head.decode(model, z, s, macro, library)
    rate = decoded["px_rate"].clamp_min(1e-8)
    theta = decoded["px_r"]
    # NB likelihood with the count-only constant omitted for all arms.
    loss = ((counts + theta) * (rate + theta).log() - counts * rate.log() - theta * theta.log()).sum(1).mean()
    return loss, rate, head.spatial(s, macro)


@torch.no_grad()
def validation(model, head, batch):
    z, s, macro, library, counts = batch
    indices = torch.arange(len(z), device=z.device).split(256)
    result = [reconstruction(model, head, batch, idx) for idx in indices]
    prediction = torch.cat([r[1] for r in result])
    spatial = torch.cat([r[2] for r in result])
    pred = (prediction / library[:, None]).mean(0).cpu().numpy()
    truth = (counts / library[:, None]).mean(0).cpu().numpy()
    return {"nll": float(sum(len(idx) * float(r[0]) for idx, r in zip(indices, result)) / len(z)),
            "pseudobulk_pearson": float(np.corrcoef(pred, truth)[0, 1]),
            "spatial_macro_covariance_squared": float(orthogonality(spatial, macro))}


def fit_macro(model, train, val, mate, epochs=3):
    start = perf_counter()
    device = train[0].device
    macro, count = train[2], train[-1]
    # Match local twin changes after removing their estimated basal-field differences.
    pooled = torch.log1p(10000 * count / train[3][:, None])
    variances = pooled.var(0)
    target = pooled[:, torch.argsort(variances, descending=True, stable=True)[:64]]
    target = target - target.mean(0)
    gram = macro.T @ macro + torch.eye(macro.shape[1], device=device)
    residual = target - macro @ torch.linalg.solve(gram, macro.T @ target)
    latent_scale = train[1].std(0).clamp_min(.1)
    base = validation(model, MacroHead(macro.shape[1]).to(device), val)
    trials = []
    best = float("inf")
    for penalty in PENALTIES:
        head = MacroHead(macro.shape[1]).to(device)
        twin_head = nn.Linear(16, residual.shape[1], bias=False).to(device)
        optimizer = torch.optim.Adam([*head.parameters(), *twin_head.parameters()], lr=.002)
        rng = np.random.default_rng(114)
        for epoch in range(epochs):
            for idx in np.array_split(rng.permutation(len(count)), (len(count) + 191) // 192):
                likelihood, _, spatial = reconstruction(model, head, train, idx)
                corr = orthogonality(spatial / latent_scale, macro[idx])
                has_mate = mate[idx] >= 0
                if has_mate.any():
                    first, second = idx[has_mate], mate[idx[has_mate]]
                    twin_s = head.spatial(train[1][second], macro[second])
                    twins = F.mse_loss(twin_head(spatial[has_mate] - twin_s), residual[first] - residual[second])
                else:
                    twins = likelihood.new_zeros(())
                loss = likelihood / 100 + penalty * corr + TWIN_WEIGHT * twins
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 5.)
                optimizer.step()
            metric = validation(model, head, val)
            trials.append({"lambda_orth": penalty, "epoch": epoch + 1, **metric})
            # Prespecified validation criterion uses clean-control reconstruction and orthogonality.
            criterion = metric["nll"] / 100 + metric["spatial_macro_covariance_squared"]
            if metric["pseudobulk_pearson"] >= .85 and criterion < best:
                best, selected = criterion, trials[-1]
                weights = {k: v.detach().clone() for k, v in head.state_dict().items()}
        print(f"T11 {model.kind}: lambda={penalty}, validation NLL={metric['nll']:.3f}", flush=True)
    if not np.isfinite(best):
        raise RuntimeError("No T11 macro head passed clean validation reconstruction")
    head.load_state_dict(weights)
    return head.eval().requires_grad_(False), {"vanilla_validation": base, "validation": selected,
                                              "trials": trials, "wall_seconds": perf_counter() - start}
