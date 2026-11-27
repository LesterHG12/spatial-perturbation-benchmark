"""Sampled exact cross-cell Jacobians for frozen checkpoints on clean lung bins."""
from time import perf_counter

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
import torch

from src.phase2_graphs import make_graph_pack
from src.phase2_runtime import FrozenData, save_json
from src.phase3_jacobian import cross_cell_factors
from src.phase3_math import exact_column_mass
from src.prepare_spac_seq_raw import DESTINATION
from src.spac_ceiling import extract_rows, ring_operator
from src.spac_cis_followup import FOLLOWUP
from src.spac_frozen_benchmark import unique_mapping
from src.spac_replication import OUT
from src.t11_cpu_data import SparseRows
from src.t11_models import MODELS, T11Model, sha256, vanilla_source
from src.t12_lr import REF

N_EDGES = 96
DEVICE = torch.device("cpu")


class CleanGraph:
    device = DEVICE
    graph_batch = FrozenData.graph_batch


def run():
    started = perf_counter()
    torch.set_num_threads(3)
    FOLLOWUP.mkdir(exist_ok=True, parents=True)
    with np.load(OUT / "strict_matches.npz", allow_pickle=False) as saved:
        graph, negative, clean, library = (saved[k] for k in ("graph", "negative", "clean_80", "library"))
    with h5py.File(DESTINATION, "r") as f:
        obs, var = (ad.io.read_elem(f[k]) for k in ("obs", "var"))
        xy = f["obsm/spatial"][:]
        mouse = obs.mouse_id.astype(str).to_numpy()
        eligible = negative & clean & (mouse == "M003")
        universe = np.flatnonzero(eligible)
        assert (graph[universe] >= 0).all()
        choices = universe[eligible[graph[universe]].any(1)]
        rng = np.random.default_rng(9822)
        receiver = np.sort(rng.choice(choices, N_EDGES, replace=False))
        sender = np.asarray([rng.choice(row[eligible[row]]) for row in graph[receiver]])
        assert (receiver != sender).all() and eligible[sender].all()
        assert obs.guide_umi_count.iloc[np.r_[receiver, sender]].eq(0).all()
        biological = np.flatnonzero(obs.is_targeting_guide.to_numpy() & (mouse == "M003"))
        from scipy.spatial import cKDTree

        distance_to_guide = float(cKDTree(xy[biological]).query(xy[np.r_[receiver, sender]])[0].min())
        assert distance_to_guide > 80
        graph_csr = sparse.csr_matrix((np.ones(15 * len(universe), dtype=np.uint8),
                                      (np.repeat(universe, 15), graph[universe].ravel())),
                                     shape=(len(obs), len(obs)))
        packed = make_graph_pack(graph_csr, receiver, eligible)
        ids = np.unique(packed["nodes"])
        normalized = extract_rows(ad.io.sparse_dataset(f["X"]), ids, library)
    section = CleanGraph()
    degree = torch.as_tensor(eligible[graph[receiver]].sum(1), dtype=torch.float32)
    tensors = torch.arange(N_EDGES)
    degree_operator = ring_operator(graph, receiver, ids, eligible)
    with h5py.File("data/processed/phase2_input.h5", "r") as f:
        hippo = ad.io.read_elem(f["genes_all"]).astype(str)
    with np.load(OUT / "cellina_mlp_transport_profiles.npz", allow_pickle=False) as saved:
        output_axis = pd.Index(hippo).get_indexer(saved["genes"])
    assert (output_axis >= 0).all()
    lung_index = unique_mapping(var, hippo)
    names = ("lr_mask", "ligand_mask", "receptor_mask", "strict_intracellular_mask")
    summaries, edges, columns = [], [], []
    for kind in MODELS:
        model_started = perf_counter()
        checkpoint, spec = vanilla_source(kind, REF)
        model = T11Model(spec).base.eval().requires_grad_(False)
        features = np.asarray(spec["full_gene_indices"], dtype=int)
        mapped = lung_index[features]
        available = mapped >= 0
        transform = sparse.csr_matrix((np.ones(available.sum(), np.float32), (mapped[available], np.flatnonzero(available))),
                                      shape=(len(var), len(features)))
        linear = (normalized @ transform).tocsr()
        expr = SparseRows(linear)
        logarithmic = linear.copy()
        logarithmic.data = np.log1p(logarithmic.data)
        log = SparseRows(logarithmic)
        means = SparseRows(degree_operator @ logarithmic)
        with h5py.File("data/processed/phase3_input.h5", "r") as f:
            masks = {name: f[name][:][features].astype(bool) for name in names}
        assert not np.any(masks["lr_mask"] & masks["strict_intracellular_mask"])
        masses = []
        for start in range(0, N_EDGES, 4):
            rows = np.arange(start, min(start + 4, N_EDGES))
            r, s = receiver[rows], sender[rows]
            readout = torch.tensor(library[r], dtype=torch.float32)
            if kind == "cellina_gat":
                nodes, links, batch, roots = section.graph_batch(packed, rows, seed_first=True)
                hit = nodes == torch.tensor(s)[batch]
                assert torch.bincount(batch[hit], minlength=len(rows)).eq(1).all()
                sender_pos = torch.nonzero(hit).ravel()
                sender_pos = sender_pos[torch.argsort(batch[sender_pos])]
                indices = np.searchsorted(ids, nodes.numpy())
                counts = (expr[indices] * torch.tensor(library[nodes.numpy(), None], dtype=torch.float32) / 10000).round()
                a, b = cross_cell_factors(model, counts, log[indices], links, batch, roots, sender_pos, readout)
            else:
                counts = (expr[np.searchsorted(ids, r)] * readout[:, None] / 10000).round()
                j = tensors[:len(rows)]
                a, b = cross_cell_factors(model, counts, log[np.searchsorted(ids, s)], None, None, j, j,
                                          readout, means[rows], degree[rows])
            # Features absent from the lung assay are constants in the transferred model.
            b[:, :, ~available] = 0
            mass = exact_column_mass(a[:, output_axis], b).double().numpy()
            assert np.isfinite(mass).all()
            masses.append(mass)
        result = np.vstack(masses)
        total = result.sum()
        feature = result.sum(0)
        lr, intra = masks["lr_mask"], masks["strict_intracellular_mask"]
        assert total > 0 and feature[~available].sum() == 0
        for i, mass in enumerate(result):
            edges.append({"model": kind, "sender_bin": int(sender[i]), "receiver_bin": int(receiver[i]),
                          "distance_um": float(np.linalg.norm(xy[sender[i]] - xy[receiver[i]])),
                          "cell_type": str(obs.cell_type.iloc[receiver[i]]), "total_mass": mass.sum(),
                          "lr_mass": mass[lr].sum(), "intracellular_mass": mass[intra].sum()})
        columns.append(pd.DataFrame({"model": kind, "gene": hippo[features], "mass": feature,
                                     "mapped_to_lung": available, **masks}))
        row = {"model": kind, "n_edges": N_EDGES, "n_output_genes": len(output_axis),
               "n_mapped_inputs": int(available.sum()), "total_mass": float(total),
               "lr_mass_fraction": float(feature[lr].sum() / total),
               "strict_intracellular_mass_fraction": float(feature[intra].sum() / total),
               "lr_feature_fraction": float((lr & available).sum() / available.sum()),
               "wall_seconds": perf_counter() - model_started, "checkpoint_sha256": sha256(checkpoint)}
        summaries.append(row)
        print(f"T09 {kind}: {N_EDGES} exact edge norms, LR mass {row['lr_mass_fraction']:.3f}", flush=True)
    pd.DataFrame(summaries).to_csv(FOLLOWUP / "jacobian_summary.csv", index=False)
    pd.DataFrame(edges).to_csv(FOLLOWUP / "jacobian_edges.csv", index=False)
    pd.concat(columns, ignore_index=True).to_csv(FOLLOWUP / "jacobian_features.csv", index=False)
    save_json(FOLLOWUP / "jacobian_audit.json", {
        "device": "cpu", "mouse": "M003", "exact_per_edge": True, "edges_per_model": N_EDGES,
        "sampling": "uniform over guide-negative clean receivers with a clean 15-NN edge; one random sender per receiver",
        "fixed": "receiver RNA and library, graph topology, frozen checkpoint parameters, and absent assay features",
        "scope": "native unmasked models; exact Jacobian Gram contraction on the common expressed output axis",
        "min_endpoint_target_distance_um": distance_to_guide,
        "wall_seconds": perf_counter() - started,
    })


if __name__ == "__main__":
    run()
