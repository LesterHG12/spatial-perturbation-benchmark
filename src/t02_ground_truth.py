"""T02 CPU: separate stratified cell-level cis QC and strictly matched purified trans rings."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONHASHSEED"] = "42"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
import gc
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
import torch
import yaml
from cis_qc import run_cis_qc
from trans_pools import RECEIVER_POOLS, single_target_labels, pool_profiles, pooled_effect, systema

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.backends.cudnn.deterministic = True
threadpool_limits(4)


def export_receiver_pools(handle, obs, expression, centers, controls, labels, loci):
    """Save actual linear-scale receiver profiles and true pooled log2FCs."""
    linear = expression.copy()
    linear.data = np.expm1(linear.data)
    graph = ad.io.read_elem(handle["obsp/knn_15"]).astype(np.float32)
    targets = np.flatnonzero(loci != "safe_harbour_ntc")
    ntc = list(loci).index("safe_harbour_ntc")
    count_rows, audit = [], []
    writer = None
    with h5py.File("outputs/phase1_center_trans_profiles.h5", "w") as output:
        ad.io.write_elem(output, "genes", expression_genes := ad.io.read_elem(handle["var"]).index.to_numpy().astype(str))
        ad.io.write_elem(output, "loci", loci)
        output.attrs["effect_units"] = "pooled linear-normalized log2FC; 1e-6 pseudocount; old mean-log differences retained separately"
        output.attrs["trans_control_exclusion_um"] = 30.0
        for pool in RECEIVER_POOLS:
            values = pool_profiles(graph, obs, expression, linear, centers, controls, pool)
            selected, precision = values["centers"], values["precision"]
            group = output.create_group(pool)
            for name in ["centers", "controls", "precision", "receiver_counts", "control_receiver_counts"]:
                group.create_dataset(name, data=values[name])
            for name in ["case_linear", "control_linear", "delta_mean_lognorm"]:
                ad.io.write_elem(group, name, values[name], dataset_kwargs={"compression": "lzf"})
            ad.io.write_elem(group, "center_locus", labels[selected])
            ad.io.write_elem(group, "center_mouse", obs.mouse_id.astype(str).to_numpy()[selected])
            ad.io.write_elem(group, "center_section", obs.section_id.astype(str).to_numpy()[selected])
            raw = np.vstack([pooled_effect(values["case_linear"][labels[selected] == locus],
                   values["control_linear"][labels[selected] == locus], precision[labels[selected] == locus]) for locus in loci])
            centered = systema(raw, targets, ntc)
            for j, locus in enumerate(loci):
                local = labels[selected] == locus
                old_delta = np.asarray(values["delta_mean_lognorm"][local].T @ precision[local]).ravel()/precision[local].sum() if local.any() else np.full(expression.shape[1], np.nan)
                frame = pd.DataFrame({"graph": "knn_15", "receiver_pool": pool, "locus": str(locus), "gene": expression_genes,
                           "n_centers": int(local.sum()), "log2fc_raw": raw[j], "log2fc_ntc_subtracted": raw[j]-raw[ntc],
                           "log2fc_systema": centered[j], "delta_raw_mean_lognorm": old_delta})
                arrow = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter("data/processed/ground_truth_trans_lineages.parquet", arrow.schema)
                writer.write_table(arrow)
                for section in sorted(obs.section_id.unique()):
                    mask = local & (obs.section_id.astype(str).to_numpy()[selected] == section)
                    count_rows.append({"receiver_pool": pool, "section_id": str(section),
                       "mouse_id": str(obs.mouse_id[obs.section_id == section].iloc[0]),
                       "locus": str(locus), "n_centers": int(mask.sum())})
            audit.append({"receiver_pool": pool, "n_centers": len(selected),
                          "loci_with_centers": int(np.isfinite(raw).all(axis=1).sum()),
                          "min_center_receivers": int(values["receiver_counts"].min()) if len(selected) else None,
                          "min_control_receivers": int(values["control_receiver_counts"].min()) if len(selected) else None})
            print(f"T02 receiver pool {pool}: {len(selected):,} centers", flush=True)
    if writer is not None:
        writer.close()
    pd.DataFrame(count_rows).to_csv("outputs/t02_receiver_pool_counts.csv", index=False)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cis-only", action="store_true", help="Re-estimate cis QC while verifying existing trans artifacts remain byte-for-byte unchanged")
    args = parser.parse_args()
    spec = yaml.safe_load(Path("experiment_spec.yaml").read_text())
    exclusion_um = float(spec["phase_1_ground_truth"]["contamination_guards"]["clean_niche_exclusion_um"])
    assert exclusion_um == 30.0
    assert json.loads(Path("outputs/t01_graph_audit.json").read_text())["status"] == "passed", "T01 has not passed"
    handle = h5py.File("data/processed/hippo_curated.h5ad", "r")
    obs = ad.io.read_elem(handle["obs"])
    var = ad.io.read_elem(handle["var"])
    xy = handle["obsm/spatial"][:]
    # Read only expression and metadata; never materialize the large denoised layers.
    expression = ad.io.read_elem(handle["X"]).astype(np.float32)
    guides = ad.io.read_elem(handle["obsm/guide_counts"])
    loci = ad.io.read_elem(handle["uns/guide_loci"]).astype(str)
    if args.cis_only:
        immutable = [Path(p) for p in ["data/processed/ground_truth_trans.parquet", "data/processed/ground_truth_trans_deconvolved.parquet",
                     "outputs/phase1_pair_manifest.parquet", "outputs/phase1_section_pseudobulk.h5"]]
        digest = lambda p: hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
        before = {str(p): digest(p) for p in immutable}
        archive = Path("outputs/history/t02_pseudobulk_v1")
        archive.mkdir(parents=True, exist_ok=True)
        for p in [Path("outputs/t02_cis_qc.csv"), Path("outputs/t02_ground_truth_audit.json"), Path("data/processed/ground_truth_cis.parquet")]:
            if p.exists() and not (archive / p.name).exists():
                shutil.copy2(p, archive / p.name)
        report = json.loads(Path("outputs/t02_ground_truth_audit.json").read_text())
        cis_report = run_cis_qc(expression, obs, guides, loci, var.index)
        after = {str(p): digest(p) for p in immutable}
        assert before == after, "Cis re-estimation changed a trans artifact"
        report.update({"status": "passed" if cis_report["gate"]["passed"] else "failed_cis_replication_gate",
                       "cis_qc_estimator": cis_report["estimator"], "cis_qc": cis_report,
                       "Lrrk2_cis_qc": cis_report["gate"]["Lrrk2"], "trans_artifact_sha256_unchanged": after})
        report.pop("stop_reason", None)
        if not cis_report["gate"]["passed"]:
            report["stop_reason"] = "Calibrated cis gate not met: benchmark rank<=4/17 AND benchmark>=100 AND FDR10>=25 required."
        for path in ["logs/t02_ground_truth_audit.json", "outputs/t02_ground_truth_audit.json"]:
            Path(path).write_text(json.dumps(report, indent=2) + "\n")
        handle.close()
        print(json.dumps(cis_report["gate"], indent=2), flush=True)
        assert cis_report["gate"]["passed"], report.get("stop_reason")
        return
    infected = (obs.guide_umi_count.to_numpy() > 0) | obs.is_perturbed.to_numpy()
    single_labels, n_targeting = single_target_labels(guides, loci)
    all_target_loci = [g for g in loci if g != "safe_harbour_ntc"]
    positive = infected & obs.analysis_eligible.to_numpy()
    safe_distances = np.full(len(obs), np.inf)
    niche_counts_30 = np.zeros(len(obs), np.int32)
    niche_counts_80 = np.zeros(len(obs), np.int32)
    for section in sorted(obs.section_id.unique()):
        rows = np.flatnonzero((obs.section_id == section).to_numpy())
        centers = rows[infected[rows]]
        if len(centers):
            tree = cKDTree(xy[centers])
            safe_distances[rows] = tree.query(xy[rows], workers=4)[0]
            niche_counts_30[rows] = tree.query_ball_point(xy[rows], 30.0, return_length=True, workers=4)
            niche_counts_80[rows] = tree.query_ball_point(xy[rows], 80.0, return_length=True, workers=4)
    benchmark = ad.io.read_elem(handle["obsp/knn_15"]).astype(np.float32)
    ring_infected_count = np.asarray(benchmark @ infected.astype(np.int32)).ravel()
    clean_control = ~infected & (safe_distances > exclusion_um) & (ring_infected_count == 0) & obs.analysis_eligible.to_numpy()
    pools = {}
    for section in sorted(obs.section_id.unique()):
        for cell_type in sorted(obs.cell_type.astype(str).unique()):
            rows = np.flatnonzero(clean_control & (obs.section_id == section).to_numpy() & (obs.cell_type == cell_type).to_numpy())
            if len(rows):
                pools[(str(section), cell_type)] = (rows, cKDTree(xy[rows]))
    def matches(cell):
        key = (str(obs.section_id.iloc[cell]), str(obs.cell_type.iloc[cell]))
        if key not in pools:
            return None
        rows, tree = pools[key]
        candidates = np.asarray(tree.query_ball_point(xy[cell], 250.0), dtype=int)
        if not len(candidates):
            return None
        candidate_rows = rows[candidates]
        distances = np.linalg.norm(xy[candidate_rows] - xy[cell], axis=1)
        keep = (distances >= 100.0) & (distances <= 250.0)
        candidate_rows, distances = candidate_rows[keep], distances[keep]
        if len(candidate_rows) < 10:
            return None
        order = np.lexsort((candidate_rows, distances))[:10]
        return candidate_rows[order], distances[order]
    raw_centers = np.flatnonzero(positive & ((n_targeting == 1) | (single_labels == "safe_harbour_ntc")))
    control_map = {}
    for center in raw_centers:
        match = matches(int(center))
        if match is not None:
            control_map[int(center)] = match
    print(f"T02: {len(control_map):,}/{len(raw_centers):,} single-target/reference centers have 10 exact-subtype controls in the 100-250um annulus", flush=True)
    assert len(control_map) > 0, "No valid matched perturbation centers"
    centers = np.array(sorted(control_map), dtype=np.int32)
    controls = np.vstack([control_map[int(c)][0] for c in centers])
    control_distances = np.vstack([control_map[int(c)][1] for c in centers])
    assert np.all((control_distances >= 100) & (control_distances <= 250))
    assert not infected[controls].any() and (safe_distances[controls] > exclusion_um).all()
    assert (niche_counts_30[controls] == 0).all() and (ring_infected_count[controls] == 0).all()
    weights = sparse.csr_matrix((np.full(len(centers) * 10, 0.1, np.float32),
                                 (np.repeat(np.arange(len(centers)), 10), controls.ravel())), shape=(len(centers), len(obs)))
    center_types = single_labels[centers]
    center_mice = obs.mouse_id.astype(str).to_numpy()[centers]
    center_sections = obs.section_id.astype(str).to_numpy()[centers]
    cis_report = run_cis_qc(expression, obs, guides, loci, var.index)
    trans_records = []
    pseudobulk = h5py.File("outputs/phase1_section_pseudobulk.h5", "w")
    ad.io.write_elem(pseudobulk, "genes", var.index.to_numpy().astype(str))
    ad.io.write_elem(pseudobulk, "loci", loci)
    manifest_writer = None
    trans_writer = None
    deconv_writer = None
    deconv_audit = []
    for graph_name in ["knn_15", "adj_contact_25um", "adj_contact_15um", "adj_paracrine_80um"]:
        graph = ad.io.read_elem(handle["obsp/" + graph_name]).astype(np.float32)
        clean_ring = graph @ sparse.diags(((~infected) & obs.analysis_eligible.to_numpy()).astype(np.float32))
        counts = np.asarray(clean_ring.sum(axis=1)).ravel()
        ring = sparse.diags(1.0 / np.maximum(counts, 1)) @ clean_ring
        # Never replace an empty matched control ring with a zero expression vector.
        valid = (counts[centers] >= 5) & (counts[controls] > 0).all(axis=1)
        selected = centers[valid]
        delta = (ring[selected] - weights[valid] @ ring) @ expression
        precision = 1.0 / (1.0 / counts[selected] + (1.0 / counts[controls[valid]]).sum(axis=1) / 100.0)
        def weighted_effect(mask):
            if not mask.any():
                return np.full(expression.shape[1], np.nan)
            return np.asarray(delta[mask].multiply(precision[mask, None]).sum(axis=0)).ravel() / precision[mask].sum()
        gene_effects = []
        for locus in loci:
            local = center_types[valid] == locus
            gene_effects.append(weighted_effect(local))
        effects = np.vstack(gene_effects).astype(np.float64)
        safe_index = list(loci).index("safe_harbour_ntc")
        target_indices = np.array([list(loci).index(g) for g in all_target_loci])
        ntc_effects = effects - effects[safe_index]
        if np.isfinite(ntc_effects[target_indices]).any():
            systema = ntc_effects - np.nanmean(ntc_effects[target_indices], axis=0)
        else:
            systema = np.full_like(ntc_effects, np.nan)
        if graph_name == "knn_15":
            assert np.isfinite(effects[safe_index]).all(), "Primary graph has no matched safe-harbour signature"
            assert np.allclose(np.nanmean(systema[target_indices], axis=0), 0, atol=1e-5, equal_nan=False)
        for j, locus in enumerate(loci):
            table = pd.DataFrame({"graph": graph_name, "locus": str(locus), "gene": var.index.astype(str),
                                  "delta_raw_mean_lognorm": effects[j], "delta_ntc_subtracted": ntc_effects[j],
                                  "delta_systema": systema[j]})
            arrow = pa.Table.from_pandas(table, preserve_index=False)
            if trans_writer is None:
                trans_writer = pq.ParquetWriter("data/processed/ground_truth_trans.parquet", arrow.schema)
            trans_writer.write_table(arrow)
        group = pseudobulk.create_group(graph_name)
        for section in sorted(obs.section_id.astype(str).unique()):
            section_effect = []
            section_sizes = []
            section_precision = []
            for locus in loci:
                mask = (center_types[valid] == locus) & (center_sections[valid] == section)
                section_sizes.append(int(mask.sum()))
                section_precision.append(float(precision[mask].sum()))
                section_effect.append(weighted_effect(mask))
            sg = group.create_group(section)
            sg.create_dataset("raw_effects", data=np.vstack(section_effect).astype(np.float32), compression="gzip")
            sg.create_dataset("n_centers", data=np.array(section_sizes, dtype=np.int32))
            sg.create_dataset("sum_precision_weights", data=np.array(section_precision, dtype=np.float64))
            sg.attrs["mouse_id"] = str(obs.mouse_id[obs.section_id == section].iloc[0])
        # The manifest stores every actual clean receiver x matched-control pair.
        for offset in np.flatnonzero(valid):
            center = int(centers[offset])
            receivers = clean_ring.getrow(center).indices
            assert not infected[receivers].any()
            table = pd.DataFrame({
                "graph": graph_name, "center_cell_id": str(obs.index[center]),
                "receiver_cell_id": np.tile(obs.index[receivers].astype(str), 10),
                "matched_control_cell_id": np.repeat(obs.index[controls[offset]].astype(str), len(receivers)),
                "receiver_guide_umi": np.tile(obs.guide_umi_count.to_numpy()[receivers], 10).astype(np.int32),
                "receiver_is_perturbed": np.tile(obs.is_perturbed.to_numpy()[receivers], 10),
                "centroid_to_control_dist_um": np.repeat(control_distances[offset], len(receivers)).astype(np.float64),
                "control_niche_perturbed_count_30um": np.repeat(niche_counts_30[controls[offset]], len(receivers)),
                "control_niche_perturbed_count_80um": np.repeat(niche_counts_80[controls[offset]], len(receivers)),
                "control_min_dist_to_guide_um": np.repeat(safe_distances[controls[offset]], len(receivers)),
                "control_ring_guide_positive_count": np.repeat(ring_infected_count[controls[offset]], len(receivers)),
                "center_n_targeting_guides": n_targeting[center]})
            arrow = pa.Table.from_pandas(table, preserve_index=False)
            if manifest_writer is None:
                manifest_writer = pq.ParquetWriter("outputs/phase1_pair_manifest.parquet", arrow.schema)
            manifest_writer.write_table(arrow)
        # Multi-guide robustness: each sender contributes ALL detected guide channels;
        # each uninfected receiver is residualized against ten local same-subtype controls.
        source_rows = np.flatnonzero(positive)
        edges = graph[source_rows].tocoo()
        edge_distances = np.linalg.norm(xy[source_rows[edges.row]] - xy[edges.col], axis=1)
        decays = np.exp(-edge_distances / 60.0).astype(np.float32)
        source_exposure = sparse.csr_matrix((decays, (edges.col, edges.row)), shape=(len(obs), len(source_rows)))
        exposure = (source_exposure @ (guides[source_rows] > 0).astype(np.float32)).tocsr()
        candidates = np.flatnonzero((np.asarray(exposure.sum(axis=1)).ravel() > 0) & ~infected & obs.analysis_eligible.to_numpy())
        receiver_rows, baseline_rows = [], []
        for cell in candidates:
            match = matches(int(cell))
            if match is not None:
                receiver_rows.append(int(cell))
                baseline_rows.append(match[0])
        if receiver_rows:
            receiver_rows = np.array(receiver_rows, dtype=np.int32)
            baseline = sparse.csr_matrix((np.full(10 * len(receiver_rows), 0.1, np.float32),
                                          (np.repeat(np.arange(len(receiver_rows)), 10), np.vstack(baseline_rows).ravel())), shape=(len(receiver_rows), len(obs)))
            select = sparse.csr_matrix((np.ones(len(receiver_rows), np.float32), (np.arange(len(receiver_rows)), receiver_rows)), shape=baseline.shape)
            design = exposure[receiver_rows]
            gram = (design.T @ design).toarray().astype(np.float64)
            rhs = ((design.T @ (select - baseline)) @ expression).toarray().astype(np.float64)
            beta = np.linalg.solve(gram + np.eye(len(loci)), rhs)
            for j, locus in enumerate(loci):
                frame = pd.DataFrame({"graph": graph_name, "locus": str(locus), "gene": var.index.astype(str), "ridge_exposure_beta": beta[j]})
                arrow = pa.Table.from_pandas(frame, preserve_index=False)
                if deconv_writer is None:
                    deconv_writer = pq.ParquetWriter("data/processed/ground_truth_trans_deconvolved.parquet", arrow.schema)
                deconv_writer.write_table(arrow)
            deconv_audit.append({"graph": graph_name, "n_uninfected_receivers": len(receiver_rows), "ridge_alpha": 1.0, "decay_um": 60.0,
                                 "baseline": "10 exact-subtype, same-section clean controls within 100-250um; no radius expansion",
                                 "multi_guide_rule": "joint additive exposure to every positive guide channel"})
        print(f"T02 {graph_name}: {len(selected):,} centers with >=5 clean receivers", flush=True)
        trans_records.append({"graph": graph_name, "n_valid_centers": len(selected)})
        del delta, ring, clean_ring, graph
        gc.collect()
    trans_writer.close()
    manifest_writer.close()
    if deconv_writer is not None:
        deconv_writer.close()
    pseudobulk.close()
    pool_audit = export_receiver_pools(handle, obs, expression, centers, controls, single_labels, loci)
    handle.close()
    report = {"task": "T02", "status": "qc_pending", "n_matched_centers": next(row["n_centers"] for row in pool_audit if row["receiver_pool"]=="All"),
              "n_annulus_matched_centers_before_ring_filter":len(centers), "graphs": trans_records,
              "receiver_filter": "guide_umi_count==0 and is_perturbed==False",
              "control_filter": "same section/subtype; 100-250um annulus; zero guide-positive cells in 30um AND 15NN ring",
              "trans_control_exclusion_um": exclusion_um, "observational_split_exclusion_um_unchanged": 80.0,
              "receiver_pool_audit": pool_audit,
              "single_target_cohort": "n_targeting_guides==1, including a possible safe-harbour co-guide; safe-harbour-only reference separately included",
              "cis_qc_estimator": cis_report["estimator"], "cis_qc": cis_report,
              "effect_units": "difference in mean log1p(10000-normalized) expression, as in the protocol's mathematical definition; not mislabeled log-fold change",
              "precision_weights": "inverse working variance 1/(1/n_clean_receivers + sum_m(1/n_clean_control_receivers_m)/100); aggregate per section, retain weights for blocked halves",
              "exposure_deconvolution": deconv_audit,
              "multi_guide_centers": "excluded from unique-locus direct signatures; all positive channels jointly included in exposure ridge"}
    lrrk = cis_report["gate"]["Lrrk2"]
    report["Lrrk2_cis_qc"] = lrrk
    if not cis_report["gate"]["passed"]:
        report["status"] = "failed_cis_replication_gate"
        report["stop_reason"] = "Updated Lrrk2 cell-level stratified cis-QC count and top-quartile gate not met; downstream tasks remain gated."
    else:
        report["status"] = "passed"
    for path in ["logs/t02_ground_truth_audit.json", "outputs/t02_ground_truth_audit.json"]:
        Path(path).write_text(json.dumps(report, indent=2) + "\n")
    assert cis_report["gate"]["passed"], report.get("stop_reason")
    assert deconv_audit, "No exposure-deconvolution robustness estimate could be computed"


if __name__ == "__main__":
    main()
