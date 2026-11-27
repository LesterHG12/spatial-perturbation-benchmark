"""A bounded, CPU-only transfer diagnostic using the frozen hippocampal checkpoints."""
import argparse
import json
from time import perf_counter

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
import torch

from src.phase2_graphs import make_graph_pack
from src.phase2_runtime import FrozenData, save_json
from src.prepare_spac_seq_raw import DESTINATION, NTC
from src.reliability import spearman
from src.spac_ceiling import extract_rows, profile, ring_operator, ring_support
from src.spac_replication import OUT
from src.t11_cpu_data import SparseRows
from src.t11_models import MODELS, T11Model, sha256, vanilla_source
from src.t12_lr import REF
from src.trans_pools import PSEUDOCOUNT, systema

ANCHOR_MOUSE = "M003"
METHODS = ("hard_zero", "lr_mask_hard_zero", "oracle_full", "oracle_secretome", "lr_mask_oracle")
NULLS = ("global_mean", "receiver_type_mean", "systema_pan_centroid", "linear_ncem")


def choose_centers(labels, mice, loci):
    rng = np.random.default_rng(901)
    sampled = []
    for target in loci:
        members = np.flatnonzero((mice == ANCHOR_MOUSE) & (labels == target))
        keep = min(len(members), 24 if target == NTC else 6)
        sampled.extend(rng.choice(members, keep, replace=False))
    return np.sort(np.asarray(sampled, dtype=int))


def unique_mapping(lung_var, hippo):
    symbols = pd.Index(lung_var.gene_symbol.astype(str))
    # Ambiguous duplicated symbols stay out of both the input and the scored feature axis.
    unique = np.flatnonzero(~symbols.duplicated(keep=False))
    return pd.Series(unique, index=symbols[unique]).reindex(hippo).fillna(-1).to_numpy(dtype=int)


class FrozenLung:
    device = torch.device("cpu")
    graph_batch = FrozenData.graph_batch

    def __init__(self, kind, spectral=False):
        gate = json.loads((OUT / "phase1_gate.json").read_text())
        assert gate["passed"], "SPAC-seq Phase 1 gate must pass before model inference"
        with h5py.File("data/processed/phase2_input.h5", "r") as saved:
            hippo = ad.io.read_elem(saved["genes_all"]).astype(str)
        checkpoint, spec = vanilla_source(kind, REF)
        self.sha = sha256(checkpoint)
        self.model = T11Model(spec).eval().requires_grad_(False)
        features = np.asarray(spec["full_gene_indices"], dtype=int)
        with h5py.File("data/processed/phase3_input.h5", "r") as f:
            self.lr = torch.as_tensor(f["lr_mask"][:][features], dtype=torch.bool)
        with np.load(OUT / "strict_matches.npz", allow_pickle=False) as f:
            centers, controls, graph, negative, library = (f[key] for key in ("centers", "controls", "graph", "negative", "library"))
        with h5py.File(OUT / "trans_moments.h5", "r") as f:
            group = f["All"]
            self.loci = ad.io.read_elem(group[ANCHOR_MOUSE]["loci"]).astype(str)
            d = [group[m] for m in ("M001", "M002")]
            if not spectral:
                lfc, variance = profile(np.stack([g["moments"][:] for g in d]), np.stack([g["weight"][:] for g in d]),
                                        np.stack([g["weight_squared"][:] for g in d]), (0, 1), variance=True)
            positive_discovery = np.stack([g["moments"][:2] for g in d]).sum(axis=(0, 1, 2)) > 0
        with h5py.File(DESTINATION, "r") as f:
            obs, lung = (ad.io.read_elem(f[k]) for k in ("obs", "var"))
            index = unique_mapping(lung, hippo)
            allowed = (index >= 0) & positive_discovery[np.maximum(index, 0)]
            self.output_index = np.flatnonzero(allowed)
            self.lung_columns = index[self.output_index]
            self.genes = hippo[self.output_index]
            self.input_columns = index[features]
            pad = np.flatnonzero(self.input_columns < 0)
            self.lr[pad] = False
            self.target_columns = pd.Index(hippo[features]).get_indexer(self.loci)
            missing = self.target_columns < 0
            self.target_columns[missing | (self.input_columns[np.maximum(self.target_columns, 0)] < 0)] = -1
            labels = obs.guide_target.astype(str).to_numpy()[centers]
            mouse = obs.mouse_id.astype(str).to_numpy()
            types = obs.cell_type.astype(str).to_numpy()
            original_guide_loci = ad.io.read_elem(f["uns/guide_loci"]).astype(str)
            locked = pd.read_csv("outputs/phase4_cpu_audits/t10_cis_validation.csv", usecols=["locus"]).locus
            self.t10_overlap = sorted(set(original_guide_loci) & set(locked))
            self.sample = choose_centers(labels, mouse[centers], self.loci)
            if spectral:
                from src.spac_cis_followup import focus_loci

                self.sample = self.sample[np.isin(labels[self.sample], focus_loci())]
            self.centers, self.controls = centers[self.sample], controls[self.sample]
            self.case_labels = pd.Index(self.loci).get_indexer(labels[self.sample])
            rows, self.precision = ring_support(graph, self.centers, self.controls, negative)
            np.testing.assert_array_equal(rows, np.arange(len(self.centers)))
            root = graph[self.centers]
            clean = negative[root]
            self.receive = root[clean]
            self.ring_size = clean.sum(1)
            self.group = np.repeat(np.arange(len(self.centers)), self.ring_size)
            self.library = torch.as_tensor(library[self.receive], dtype=torch.float32)
            close = graph[self.receive]
            self.degree = negative[close].sum(1)
            self.connected = torch.from_numpy((close == self.centers[self.group, None]).any(1))
            self.pack = None
            needed = np.r_[self.centers, self.controls.ravel(), self.receive, close.ravel(), graph[self.controls].ravel()]
            if kind == "cellina_gat":
                roots = np.flatnonzero((mouse == ANCHOR_MOUSE) & (graph[:, 0] >= 0))
                operator = sparse.csr_matrix(
                    (np.ones(len(roots) * 15, dtype=np.uint8), (np.repeat(roots, 15), graph[roots].ravel())),
                    shape=(len(obs), len(obs)),
                )
                self.pack = make_graph_pack(operator, self.receive, negative, self.centers[self.group])
                needed = np.r_[needed, self.pack["nodes"]]
            self.rows = np.unique(needed)
            matrix = ad.io.sparse_dataset(f["X"])
            expression = extract_rows(matrix, self.rows, library)
            valid = self.input_columns >= 0
            mapping = sparse.csr_matrix((np.ones(int(valid.sum()), np.float32),
                                         (self.input_columns[valid], np.flatnonzero(valid))),
                                        shape=(len(lung), len(features)))
            selected = (expression @ mapping).tocsr()
            self.in_linear = SparseRows(selected)
            log = selected.copy()
            log.data = np.log1p(log.data)
            self.in_log = SparseRows(log)
            self.input_lib = torch.tensor(library[self.rows], dtype=torch.float32)
            ring = ring_operator(graph, self.receive, self.rows, negative)
            self.baseline_sum = SparseRows((ring @ log).multiply(self.degree[:, None]).tocsr())
            self.wt = self.in_linear[self.position(self.controls)].mean(1)
            self.zero = self.wt.clone()
            target = self.target_columns[self.case_labels]
            keep = target >= 0
            self.zero[np.flatnonzero(keep), target[keep]] = 0
            self.oracle = self.wt.clone()
            sender = self.in_linear[self.position(self.centers)]
            strata = pd.DataFrame({"type": types[self.centers], "locus": labels[self.sample]})
            for (cell, locus), indices in strata.groupby(["type", "locus"]).indices.items():
                if locus != NTC:
                    self.oracle[indices] = sender[indices].mean(0)
            self.oracle_lr = torch.where(self.lr, self.oracle, self.wt)
            observed_rings = ring_operator(graph, self.centers, self.rows, negative)
            root_controls = ring_operator(graph, self.controls.ravel(), self.rows, negative)
            average = sparse.csr_matrix((np.full(len(self.centers)*10, .1, np.float32),
                                         (np.repeat(np.arange(len(self.centers)), 10), np.arange(len(self.centers)*10))),
                                        shape=(len(self.centers), len(self.centers)*10))
            expression = expression[:, self.lung_columns]
            raw_observed = (observed_rings @ expression).tocsr()
            self.matched = ((average @ root_controls) @ expression).tocsr()
            if spectral:
                self.spectral_truth = (raw_observed - self.matched).toarray()
                self.spectral_xy = f["obsm/spatial"][self.centers]
                return
        self.ntc = int(np.flatnonzero(self.loci == NTC)[0])
        self.target_family = np.flatnonzero(self.loci != NTC)
        self.buckets = [np.flatnonzero(self.case_labels == k) for k in range(len(self.loci))]
        assert all(len(rows) for rows in self.buckets)
        self.reference = np.stack([self.pooled(self.matched, ids) for ids in self.buckets])
        self.truth = self.residual([self.pooled(raw_observed, ids) for ids in self.buckets])
        discovery = systema(lfc[:, self.lung_columns], self.target_family, self.ntc)
        v = variance[:, self.lung_columns]
        v = v + v[self.target_family].sum(0) / len(self.target_family)**2 - 2 * v / len(self.target_family)
        score = np.abs(discovery) / np.sqrt(np.maximum(v, 1e-16))
        self.panels = np.argsort(-score, axis=1, kind="stable")[:, :200]
        self.panel_weight = np.take_along_axis(score, self.panels, axis=1)
        self.ceiling = pd.read_csv(OUT / "split_half_ceiling.csv").query("receiver_pool == 'All'").set_index("locus")

    def position(self, rows):
        index = np.searchsorted(self.rows, rows)
        np.testing.assert_array_equal(self.rows[index], rows)
        return index

    def pooled(self, expr, ids):
        w = self.precision[ids]
        return np.asarray(expr[ids].T @ w).ravel() / w.sum()

    def residual(self, shifted):
        raw = np.log2((np.asarray(shifted) + PSEUDOCOUNT) / (self.reference + PSEUDOCOUNT))
        return systema(raw, self.target_family, self.ntc)

    def score(self, pred, method, kind):
        records = []
        for k in self.target_family:
            truth, estimated = self.truth[k], pred[k]
            panel = self.panels[k]
            locus = self.loci[k]
            rho = lambda a, b, w=None: spearman(a, b, w) if np.ptp(b) > 1e-12 else 0.
            point = self.ceiling.loc[locus]
            addressable = self.target_columns[k] >= 0
            exposed = bool(addressable and self.lr[self.target_columns[k]])
            weighted = rho(truth[panel], estimated[panel], self.panel_weight[k])
            records.append({
                "model": kind, "intervention": method, "locus": locus, "receiver_pool": "All", "heldout_mouse": ANCHOR_MOUSE,
                "n_matched_centers": len(self.buckets[k]), "lung_high_tier": bool(point.high),
                "target_available_in_checkpoint": bool(addressable), "target_exposed_by_lr_mask": exposed,
                "de_weighted_primary": weighted, "all_gene_systema_rho": rho(truth, estimated),
                "out_of_mouse_de_rho": rho(truth[panel], estimated[panel]),
                "pct_ceiling_recovered": 100 * weighted / point.r_ceil_full if point.r_ceil_full > 0 else np.nan,
                "oracle_uses_edited_sender_rna": method.startswith("oracle") or method == "lr_mask_oracle",
            })
        return records


@torch.inference_mode()
def run(kind, spectral=False):
    start = perf_counter()
    torch.set_num_threads(4)
    context = FrozenLung(kind, spectral)
    print(f"{kind}: {len(context.centers):,} sampled matched centers, {len(context.receive):,} receiver instances, "
          f"{len(context.genes):,} shared expressed output genes", flush=True)
    methods = {"hard_zero": context.zero, "lr_mask_hard_zero": context.zero,
               "oracle_full": context.oracle, "oracle_secretome": context.oracle_lr, "lr_mask_oracle": context.oracle}
    total = np.zeros((len(methods), len(context.centers), len(context.genes)), dtype=np.float32)
    sums = torch.from_numpy(total)
    gat = kind == "cellina_gat"
    batch_size = 16 if gat else 48
    for offset in range(0, len(context.receive), batch_size):
        rows = np.arange(offset, min(offset + batch_size, len(context.receive)))
        case = context.group[rows]
        library = context.library[rows]
        if gat:
            nodes, edges, batch, _ = context.graph_batch(context.pack, rows, seed_first=True)
            local = context.position(nodes.numpy())
            focal = nodes == torch.as_tensor(context.centers[case])[batch]
            source = case[batch[focal]]
            original_log = context.in_log[local]
            root_count = (context.in_linear[local] * context.input_lib[local, None] / 10000.).round()

            def read(state, masked):
                log = original_log.clone()
                log[focal] = torch.log1p(state[source])
                if masked:
                    log *= context.lr
                features = context.model.base.encode(root_count, torch.expm1(log), edges, len(rows))
                return context.model.readout(features, library, None)[:, context.output_index]
        else:
            local = context.position(context.receive[rows])
            root_count = (context.in_linear[local] * context.input_lib[local, None] / 10000.).round()
            base = context.baseline_sum[rows]
            edge = context.connected[rows]
            denom = (torch.as_tensor(context.degree[rows]) + edge).clamp_min(1)[:, None]

            def read(state, masked):
                mean = (base + torch.log1p(state[case]) * edge[:, None]) / denom
                if masked:
                    mean *= context.lr
                features = context.model.base.encode(root_count, mean)
                return context.model.readout(features, library, None)[:, context.output_index]
        factual = {masked: read(context.wt, masked) for masked in (False, True)}
        for j, (method, values) in enumerate(methods.items()):
            masked = method.startswith("lr_mask")
            change = values[case] != context.wt[case]
            if masked:
                change &= context.lr
            if change.any():
                delta = read(values, masked) - factual[masked]
                delta[~change.any(1)] = 0
                assert torch.isfinite(delta).all()
                sums[j].index_add_(0, torch.as_tensor(case), delta)
        if offset % (batch_size * 80) == 0:
            print(f"{kind}: {rows[-1] + 1}/{len(context.receive)} receiver instances", flush=True)
    if spectral:
        from src.spac_spectral_followup import export

        export(kind, context, total / context.ring_size[None, :, None].astype(np.float32), list(methods), start)
        return
    results = []
    raw = {}
    for j, method in enumerate(methods):
        shifted = []
        for ids in context.buckets:
            base = context.matched[ids].toarray()
            delta = total[j, ids] / context.ring_size[ids, None]
            shifted.append(np.average(np.maximum(base + delta, 0.), axis=0, weights=context.precision[ids]))
        raw[method] = context.residual(shifted)
        results.extend(context.score(raw[method], method, kind))
    if kind == "cellina_mlp":
        for method in NULLS:
            results.extend(context.score(np.zeros_like(context.truth), method, "t04_baseline"))
    pd.DataFrame(results).to_csv(OUT / f"{kind}_transport.csv", index=False)
    np.savez_compressed(OUT / f"{kind}_transport_profiles.npz", genes=context.genes, loci=context.loci,
                        matched_centers=context.centers, truth=context.truth, **raw)
    save_json(OUT / f"{kind}_transport_audit.json", {
        "device": "cpu", "scope": "frozen hippocampal checkpoint transfer, All receiver pool only",
        "checkpoint_sha256": context.sha, "wall_seconds": perf_counter() - start,
        "heldout_mouse": ANCHOR_MOUSE, "panel_discovery_mice": ["M001", "M002"],
        "sampling": "at most six centers for each complete lung locus and 24 NTCs; geometry-only seeded sampling",
        "n_centers": len(context.centers), "n_receiver_instances": len(context.receive),
        "n_genes": len(context.genes), "n_checkpoint_input_features_mapped": int((context.input_columns >= 0).sum()),
        "n_target_loci_addressable": int((context.target_columns[context.target_family] >= 0).sum()),
        "locked_t10_overlap": context.t10_overlap,
        "lr_mask_scope": "frozen LIANA channel mask on all spatial inputs; lung receptor gates not refit",
        "normalization": "matched-control anchored lung log2FC on shared expressed uniquely mapped genes",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--spectral", action="store_true", help="Replay the fixed 41-locus subset for T08")
    args = parser.parse_args()
    run(args.model, args.spectral)
