"""Evaluate frozen CPU backbones with masked and learned LR-only messages."""
import argparse
from time import perf_counter

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch

from src.phase2_interventions import sender_states
from src.phase2_runtime import save_json
from src.phase3_runtime import oracle_sender_states
from src.phase4_metrics import OUT, PROFILES, Scorer
from src.t10_broad_cis import METHOD, PILOT_DIR, broad_sender_states
from src.t11_cpu_data import CpuT11Data, SparseRows
from src.t11_models import MODELS, MOUSE, sha256
from src.t12_lr import LRAdapter, LRContext, PACK, load_models
from src.trans_pools import GLIAL_TYPES, NEURONAL_TYPES, PSEUDOCOUNT, RECEIVER_POOLS

T10_ROOT = OUT.parent / "phase4_cpu_audits"
FIT = T10_ROOT / "t10_broad_ridge.csv"
FULL = "oracle_full"
SECRET = "oracle_secretome_surfaceome"
HARD = "hard_zero"


class PoolAccumulator:
    """Clip per ring, then precision-pool matched controls and model shifts."""
    def __init__(self, centers, streams, scorer):
        self.streams = streams
        self.scorer = scorer
        self.pools = []
        n_loci, n_genes = len(scorer.loci), len(scorer.genes)
        with h5py.File(PROFILES, "r") as source:
            for pool in RECEIVER_POOLS:
                group = source[pool]
                ids = pd.Index(group["centers"][:]).get_indexer(centers)
                valid = ids >= 0
                positions = np.flatnonzero(valid)
                indices = ids[valid]
                control = ad.io.sparse_dataset(group["control_linear"])[indices]
                weights = group["precision"][indices]
                labels = ad.io.read_elem(group["center_locus"])[indices]
                locus = pd.Index(scorer.loci).get_indexer(labels)
                self.pools.append((positions, control, weights, locus,
                                   np.bincount(locus, weights, minlength=n_loci)))
        self.predicted = np.zeros((len(streams), len(RECEIVER_POOLS), n_loci, n_genes))
        self.control = np.zeros((len(RECEIVER_POOLS), n_loci, n_genes))

    def add(self, first, n, counts, sums):
        for p, (positions, control, weights, loci, _) in enumerate(self.pools):
            i = np.flatnonzero((positions >= first) & (positions < first + n))
            if not len(i):
                continue
            offset = positions[i] - first
            assert (counts[p, offset] > 0).all()
            ref = control[i].toarray().astype(np.float32)
            w = weights[i, None]
            np.add.at(self.control[p], loci[i], w * ref)
            for j, store in enumerate(sums):
                delta = store[p, offset].numpy() / counts[p, offset, None].astype(np.float32)
                np.add.at(self.predicted[j, p], loci[i], w * np.maximum(ref + delta, 0))

    def finish(self):
        result = {}
        for j, stream in enumerate(self.streams):
            raw = {}
            for p, pool in enumerate(RECEIVER_POOLS):
                weight = self.pools[p][-1][:, None]
                assert (weight > 0).all()
                raw[pool] = np.log2((self.predicted[j, p] / weight + PSEUDOCOUNT) /
                                    (self.control[p] / weight + PSEUDOCOUNT)).astype(np.float32)
            result[stream] = raw
        return result


def load_adapter(kind, context, checkpoint):
    saved = torch.load(OUT / f"{kind}_adapter.pt", weights_only=True, map_location="cpu")
    assert saved["checkpoint"] == checkpoint
    assert saved["pairs"] == context.pairs[["ligand", "receptor"]].values.tolist()
    state = saved["state_dict"]
    adapter = LRAdapter(saved["initial_lengths"], state["scale"], state["mean"], state["std"])
    adapter.load_state_dict(state, strict=True)
    return adapter.eval()


@torch.inference_mode()
def run(kind):
    started = perf_counter()
    data = CpuT11Data(MOUSE)
    models, macro, checkpoint = load_models(kind, data)
    scorer = Scorer()
    np.testing.assert_array_equal(scorer.genes, data.genes)
    lr = LRContext(data)
    gat = kind == "cellina_gat"
    adapter = None if gat else load_adapter(kind, lr, checkpoint["t11"])
    with np.load(PACK, allow_pickle=False) as packet:
        pack = {key: packet[key] for key in packet.files}
    centers, case, receivers = (pack[key] for key in ("centers", "case_index", "roots"))
    labels = pack["center_labels"].astype(str)
    selected = np.flatnonzero(data.obs.mouse_id.astype(str).to_numpy()[centers] == MOUSE)
    assert (np.diff(case) >= 0).all() and (np.diff(selected) == 1).all()
    lo, hi = int(selected[0]), int(selected[-1]) + 1
    with np.load(f"outputs/phase2_baselines/{MOUSE}.npz", allow_pickle=False) as parameters:
        wt, _, states, _, _ = sender_states(data, centers, pack["controls"], labels, parameters)
    oracle, _ = oracle_sender_states(data, centers, labels, wt)
    broad, audit = broad_sender_states(data, centers, labels, wt, states[HARD], PILOT_DIR, pd.read_csv(FIT))
    states = {HARD: states[HARD], METHOD: broad, FULL: oracle[FULL], SECRET: oracle[SECRET]}
    assert torch.equal(states[FULL][:, lr.lr_mask], states[SECRET][:, lr.lr_mask])
    logged = {"wt": torch.log1p(wt), **{key: torch.log1p(value) for key, value in states.items()}}
    active = {key: (value != logged["wt"]).any(1) for key, value in logged.items()}
    lr_active = {key: (value[:, lr.lr_mask] != logged["wt"][:, lr.lr_mask]).any(1)
                 for key, value in logged.items()}
    receiver_type = data.obs.cell_type.astype(str).to_numpy()[receivers]
    masks = [np.ones(len(case), bool), np.isin(receiver_type, list(NEURONAL_TYPES)),
             np.isin(receiver_type, list(GLIAL_TYPES))]
    by_mode = [("mask", key, (HARD, METHOD, FULL)) for key in models] + [("oracle", "vanilla", (FULL, SECRET))]
    if adapter is not None:
        by_mode.append(("adapter", "t11", (HARD, METHOD, FULL)))
    streams = [(mode, variant, method) for mode, variant, methods in by_mode for method in methods]
    accum = PoolAccumulator(centers[selected], streams, scorer)
    if not gat:
        negative = ((data.obs.guide_umi_count == 0) & ~data.obs.is_perturbed & data.obs.analysis_eligible).to_numpy()
        graph = data.graph.copy()
        graph.data *= negative[graph.indices]
        graph.eliminate_zeros()
        unique, lookup = np.unique(receivers, return_inverse=True)
        operator = graph[unique]
        neighbor_sum = SparseRows(operator @ data.x.matrix)
        degree = np.diff(operator.indptr)
        connected = np.asarray(data.graph[receivers, centers[case]]).ravel() > 0

    batch_size = 16 if gat else 32
    # Rings arrive in case order. Retain only a small block of dense ring sums.
    forward_start = perf_counter()
    row_ptr = np.searchsorted(case, np.arange(len(centers) + 1))
    for first in range(lo, hi, 32):
        last = min(first + 32, hi)
        rows = np.arange(row_ptr[first], row_ptr[last])
        counts = np.stack([np.bincount(case[rows[mask[rows]]] - first, minlength=last - first) for mask in masks])
        sums = {stream: torch.zeros((3, last - first, len(data.genes))) for stream in streams}
        for start in range(0, len(rows), batch_size):
            picked = rows[start:start + batch_size]
            ids, root = case[picked], receivers[picked]
            gate = lr.channel_gate[lr.type_ids[root]]
            library, b = data.library[root], macro[root]
            root_count = data.count_features[root]
            z = {}
            if gat:
                nodes, edges, batch, _ = data.graph_batch(pack, picked, seed_first=True)
                is_focal = nodes == torch.as_tensor(centers[ids])[batch]
                source = ids[batch[is_focal]]
                initial = data.x[nodes]
                batch_zero = torch.zeros((len(nodes), 1), dtype=torch.long)
                assert not is_focal[:len(root)].any()
                pre_mask = {key: module.base.module.z_encoder(torch.log(1 + root_count), batch_zero[:len(root)])[0]
                            for key, module in models.items()}
                node_gate = gate[batch]

                def encode(variant, name, masked):
                    log = initial.clone()
                    log[is_focal] = logged[name][source]
                    if masked:
                        log *= node_gate
                    model = models[variant].base.module
                    qsm = model.s_encoder(log, edges, batch_zero, batch_size=len(root))[0]
                    return {"qzm": pre_mask[variant], "qsm": qsm}
            else:
                base = neighbor_sum[lookup[picked]]
                edge = torch.from_numpy(connected[picked])
                denominator = (torch.from_numpy(degree[lookup[picked]]) + edge).clamp_min(1)[:, None]

                def encode(variant, name, masked):
                    log = (base + logged[name][ids] * edge[:, None]) / denominator
                    return models[variant].base.encode(root_count, log * gate if masked else log)

                def adapter_latent(name):
                    profile = wt if name == "wt" else states[name]
                    terms = lr.edge_terms(data, graph, root, centers[ids], profile[ids])
                    return {"qzm": z["t11"], "qsm": adapter(*terms, len(root))}

                if adapter is not None:
                    z["t11"] = encode("t11", "wt", True)["qzm"]
            for mode, variant, methods in by_mode:
                model = models[variant]
                read = adapter_latent if mode == "adapter" else (
                    lambda name: encode(variant, name, mode == "mask")
                )
                factual = model.readout(read("wt"), library, b)
                for method in methods:
                    changed = (active if mode == "oracle" else lr_active)[method][ids]
                    if not changed.any():
                        continue
                    value = model.readout(read(method), library, b) - factual
                    value[~changed] = 0.
                    assert torch.isfinite(value).all()
                    storage = sums[mode, variant, method]
                    for p, mask in enumerate(masks):
                        good = mask[picked]
                        storage[p].index_add_(0, torch.as_tensor(ids[good] - first), value[good])
        accum.add(first - lo, last - first, counts, sums.values())
        if ((first - lo) // 32) % 8 == 0:
            print(f"{kind}: {last - lo}/{hi - lo} Mouse 2 rings", flush=True)
    forward_seconds = perf_counter() - forward_start
    profiles = accum.finish()
    for mode, variant, method in list(profiles):
        if mode in {"mask", "adapter"} and method == FULL:
            profiles[mode, variant, SECRET] = profiles[mode, variant, FULL]
    out = OUT / kind
    out.mkdir(exist_ok=True)
    records = []
    for (mode, backbone, intervention), raw in profiles.items():
        records.extend(scorer.score(raw, model=kind, mode=mode, backbone=backbone, intervention=intervention))
    pd.DataFrame(records).to_csv(out / "t12_scores.csv", index=False)
    np.savez_compressed(out / "t12_profiles.npz", genes=data.genes, loci=scorer.loci,
                        **{"/".join((*stream, pool)): raw for stream, values in profiles.items() for pool, raw in values.items()})
    save_json(out / "t12_audit.json", {
        "device": "cpu", "forward_seconds": forward_seconds, "wall_seconds": perf_counter() - started,
        "models": checkpoint, "broad_tcis_fit_sha256": sha256(FIT), "fitted_cis_loci": audit["fitted_loci"],
        "t12a_mask_gene_count": int((lr.channel_gate != 0).any(0).sum()),
        "available_complex_pairs": lr.supported_pairs, "t12b_channels": len(lr.pairs) if adapter is not None else 0,
        "receiver_gate": "train subtype receptor mean smoothed with three nearest training subtype profiles",
        "gat_gate": "one gate per root applied throughout its two-hop subgraph" if gat else None,
        "gradient_sar": {"lr_only_structural_fraction_if_nonzero": 1.,
                         "scope": "fixed intrinsic receiver state and fixed subtype; excluded columns removed upstream of every spatial path",
                         "oracle_inside_mask_equality_verified": True},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    run(parser.parse_args().model)
