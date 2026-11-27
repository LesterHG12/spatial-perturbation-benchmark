"""Memory-limited CPU access to the sealed T11 inputs."""
import os
from pathlib import Path

import anndata as ad
import h5py
from numba import config as numba_config
import numpy as np
import pandas as pd
import torch

from src.phase2_runtime import FrozenData, seed_all


def indices(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.int64)


class SparseRows:
    def __init__(self, matrix, columns=None):
        self.matrix, self.columns = matrix, columns

    def __getitem__(self, value):
        rows = indices(value)
        flat = rows.reshape(-1)
        unique, inverse = np.unique(flat, return_inverse=True)
        matrix = self.matrix[unique]
        if self.columns is not None:
            matrix = matrix[:, self.columns]
        dense = matrix.toarray().astype(np.float32, copy=False)[inverse]
        return torch.from_numpy(dense.reshape(*rows.shape, dense.shape[-1]))


class NeighborRows:
    def __init__(self, graph, expression, eligible):
        coo = graph.tocoo()
        keep = eligible[coo.row] & eligible[coo.col]
        self.graph = type(graph)((np.ones(keep.sum(), dtype=np.float32), (coo.row[keep], coo.col[keep])), shape=graph.shape).tocsr()
        self.expression = expression

    def __getitem__(self, value):
        rows = indices(value)
        graph = self.graph[rows]
        degree = np.asarray(graph.sum(axis=1)).ravel()
        dense = (graph @ self.expression).toarray().astype(np.float32)
        dense /= np.maximum(degree, 1)[:, None]
        return torch.from_numpy(dense)


class CpuT11Data:
    graph_batch = FrozenData.graph_batch
    load_pack = FrozenData.load_pack

    def __init__(self, heldout):
        cache = Path("outputs/phase4_cpu_t11/numba_cache").resolve()
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["NUMBA_CACHE_DIR"] = str(cache)
        numba_config.CACHE_DIR = str(cache)
        seed_all()
        torch.set_num_threads(4)
        self.device = torch.device("cpu")
        self.heldout = heldout
        self.source = h5py.File("data/processed/phase2_input.h5", "r")
        source = self.source
        self.obs = ad.io.read_elem(source["obs"])
        self.genes = ad.io.read_elem(source["genes_all"]).astype(str)
        self.union_indices = ad.io.read_elem(source["full_gene_indices"])
        self.features = source["fold_features/" + heldout][:]
        self.full_indices = self.union_indices[self.features]
        self.graph = ad.io.read_elem(source["graph"]).tocsr()
        expression = ad.io.read_elem(source["lognorm"])[:, self.features].tocsr()
        self.x = SparseRows(expression)
        self.counts = ad.io.sparse_dataset(source["counts_all"])
        self.count_features = SparseRows(self.counts, self.full_indices)
        self.library = torch.as_tensor(self.obs.phase2_full_library.to_numpy(copy=True))
        self.clean = self.obs.is_clean_control.to_numpy() & self.obs.analysis_eligible.to_numpy()
        mouse = self.obs.mouse_id.astype(str).to_numpy()
        self.train = np.flatnonzero(self.clean & (mouse != heldout))
        self.val = np.flatnonzero(self.clean & (mouse == heldout))
        assert not self.obs.is_targeting_guide.iloc[self.train].any()
        assert (self.obs.min_dist_to_targeting_cell_um.iloc[self.train] > 80).all()
        coo = self.graph.tocoo()
        assert (mouse[coo.row] == mouse[coo.col]).all()
        del coo
        self.clean_mean = NeighborRows(self.graph, expression, self.clean)
        labels = self.obs.cell_type.astype(str) + "|" + self.obs.anatomical_region.astype(str)
        self.domain_names = np.array(sorted(labels.unique()))
        self.domains = pd.Index(self.domain_names).get_indexer(labels)

    def target_counts(self, ids):
        return SparseRows(self.counts)[ids]
