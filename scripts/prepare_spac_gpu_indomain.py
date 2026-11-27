"""Freeze the exact SPAC-seq eval cohort, folds, and GPU preflight artifacts."""
import hashlib
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.prepare_spac_seq_raw import DESTINATION, NTC
from src.spac_cis_followup import FOLLOWUP, focus_loci, modeled_panel
from src.spac_multiring_followup import physical_rings
from src.spac_replication import OUT

RUN = OUT / "gpu_indomain"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lock_hippocampus():
    parent = Path("outputs")
    exact = [
        "primary_evaluation_loci.json", "phase1_split_half_ceiling.csv",
        "phase2_zero_shot_metrics.csv", "phase3_diagnostics_summary.json",
        "phase3_oracle_summary.csv", "phase3_oracle_cis_results.csv",
        "phase4_ablation_ladder.csv", "phase4_ablation_summary.csv",
        "phase4_identifiability_score.csv", "phase4_identifiability_correlations.csv",
        "phase4_cpu_t11/t11_gate.json", "phase4_cpu_audits/t11_null_corrected_gate.json",
        "phase4_cpu_audits/t10_broad_ridge.csv", "phase4_cpu_audits/t10_cis_validation.csv",
        "phase4_cpu_audits/t10_broad_trans_pairs.csv", "phase4_colab/pilot_results/t10_pilot_fit.npz",
        "phase4_final/phase4_completion_audit.json",
    ]
    candidates = [parent / name for name in exact]
    for pattern in ("phase2_checkpoints/*.pt", "phase4_cpu_t11/*/*/best.pt",
                    "phase4_final/*_adapter.pt", "paper_figures/*.pdf",
                    "phase3_jacobian/*_genes.csv", "phase3_jacobian/*_audit.json"):
        candidates.extend(sorted(parent.glob(pattern)))
    return {p.as_posix(): digest(p) for p in candidates if p.is_file()}


def freeze_cohort():
    with np.load(OUT / "strict_matches.npz", allow_pickle=False) as f:
        center, controls, graph, negative, clean = (
            f[k] for k in ("centers", "controls", "graph", "negative", "clean_80")
        )
    with np.load(OUT / "cellina_mlp_transport_profiles.npz", allow_pickle=False) as f:
        original_m003 = f["matched_centers"]
    with h5py.File(DESTINATION, "r") as f:
        obs, var = ad.io.read_elem(f["obs"]), ad.io.read_elem(f["var"])
        xy = f["obsm/spatial"][:]
    genes, features = modeled_panel(var)
    assert len(genes) == len(features) == 2787 and len(set(genes)) == 2787
    mice = obs.mouse_id.astype(str).to_numpy()
    labels = obs.guide_target.astype(str).to_numpy()
    types = obs.cell_type.astype(str).to_numpy()
    loci = np.asarray([*focus_loci(), NTC])
    assert len(loci) == 42
    criteria = pd.read_csv(FOLLOWUP / "multiring_reliability.csv")
    high = set(criteria.loc[criteria.graph.eq("knn_15") & criteria.high, "locus"])
    assert len(high) == 34
    expected = pd.read_csv(FOLLOWUP / "multiring_locus_support.csv").query("graph == 'knn_15'")
    rng = np.random.default_rng(901)
    samples, records, train = [], [], {}
    for mouse in sorted(set(mice)):
        candidate = np.flatnonzero((mice[center] == mouse) & np.isin(labels[center], loci))
        if mouse == "M003":
            chosen = candidate[np.isin(center[candidate], original_m003)]
        else:
            chunks = [candidate[labels[center[candidate]] == label] for label in loci]
            chosen = np.sort(np.concatenate([rng.choice(ids, min(len(ids), 24 if loc == NTC else 6), replace=False)
                                             for loc, ids in zip(loci, chunks)]))
        roots = np.unique(np.r_[center[chosen], controls[chosen].ravel()])
        a, b = np.searchsorted(roots, center[chosen]), np.searchsorted(roots, controls[chosen])
        valid = np.ones(len(chosen), bool)
        neg = np.flatnonzero((mice == mouse) & negative)
        counts_by_ring = [negative[graph[roots]].sum(1)]
        for low, high_um in ((0, 25), (25, 80)):
            _, count = physical_rings(xy, roots, neg, low, high_um)
            counts_by_ring.append(count)
        for count in counts_by_ring:
            valid &= (count[a] >= 5) & (count[b] >= 1).all(1)
        selected = chosen[valid]
        actual = pd.Series(labels[center[selected]]).value_counts().reindex(loci, fill_value=0)
        prior = expected[expected.mouse.eq(mouse)].set_index("locus").n_centers.reindex(loci)
        np.testing.assert_array_equal(actual.to_numpy(), prior.to_numpy())
        samples.extend(selected)
        train[mouse] = np.flatnonzero(clean & (mice == mouse))
        targets = obs.is_targeting_guide.to_numpy()
        assert not targets[train[mouse]].any()
        guide_xy = xy[(mice == mouse) & targets]
        distance = cKDTree(guide_xy).query(xy[train[mouse]], workers=2)[0]
        assert (distance > 80).all()
        assert (graph[train[mouse]] >= 0).all()
        edges = clean[graph[train[mouse]]] & (mice[graph[train[mouse]]] == mouse)
        records.append({"mouse": mouse, "exact_matched_centers": int(len(selected)),
                        "high_locus_centers": int(np.isin(labels[center[selected]], sorted(high)).sum()),
                        "ntc_centers": int((labels[center[selected]] == NTC).sum()),
                        "clean_nodes_excluding_target_neighborhoods": len(train[mouse]),
                        "clean_edges": int(edges.sum()), "min_clean_target_distance_um": float(distance.min())})
    selected = np.asarray(samples, dtype=np.int32)
    assert len(selected) == 602
    study_centers, study_controls = center[selected], controls[selected]
    in_high = np.isin(labels[study_centers], sorted(high))
    assert np.all(mice[study_controls] == mice[study_centers, None])
    assert np.all(types[study_controls] == types[study_centers, None])
    assert negative[graph[study_controls]].all()
    distances = np.linalg.norm(xy[study_controls] - xy[study_centers, None], axis=-1)
    assert ((100 <= distances) & (distances <= 250)).all()
    cis = pd.read_csv(FOLLOWUP / "cis_summary.csv").set_index("locus")
    guides = pd.DataFrame({"locus": sorted(high)}).join(cis[["target_tested", "target_lfc", "target_fdr"]], on="locus")
    with h5py.File("data/processed/phase2_input.h5", "r") as f:
        hippo_genes = pd.Index(ad.io.read_elem(f["genes_all"]).astype(str))
    with h5py.File("data/processed/phase3_input.h5", "r") as f:
        ix = hippo_genes.get_indexer(guides.locus)
        assert (ix >= 0).all()
        guides["direct_surface_or_ligand"] = f["lr_mask"][:][ix]
        guides["strict_intracellular"] = f["strict_intracellular_mask"][:][ix]
    guides["pseudocount_sensitive_lfc"] = (~guides.target_tested) & guides.target_lfc.abs().gt(8.)
    guides.to_csv(RUN / "target_strata.csv", index=False)
    pd.DataFrame(records).to_csv(RUN / "cohort_counts.csv", index=False)
    np.savez_compressed(RUN / "cohort_manifest.npz", centers=study_centers, controls=study_controls,
                        locus=labels[study_centers].astype(str), mouse=mice[study_centers].astype(str),
                        receiver_knn=graph[study_centers],
                        control_knn=graph[study_controls], high_scored=in_high, high_loci=np.asarray(sorted(high)),
                        genes=genes.astype(str), gene_indices=features,
                        **{f"clean_candidates_{mouse}": ids for mouse, ids in train.items()})
    return records, guides


def lr_reference():
    lung = pd.read_csv(FOLLOWUP / "jacobian_features.csv")
    rows = []
    rng = np.random.default_rng(9071)
    for dataset in ("hippocampus", "spac_frozen_transfer"):
        models = ("cellina_mlp", "cellina_gat") if dataset == "hippocampus" else (
            "cellina_mlp", "cellina_gat", "refspatialvae"
        )
        for model in models:
            if dataset == "hippocampus":
                data = pd.read_csv(Path("outputs/phase3_jacobian") / f"{model}_genes.csv")
                mass = data.squared_frobenius_mass.to_numpy()
            else:
                data = lung[lung.model.eq(model) & lung.mapped_to_lung]
                mass = data.mass.to_numpy()
                assert len(mass) == 2787
            mass = mass / mass.sum()
            lr = data.lr_mask.to_numpy(dtype=bool)
            total_lr = int(lr.sum())
            rate = total_lr / len(mass)
            observed = mass[lr].sum()
            tail, trials = 0, 10000
            for _ in range(trials // 200):
                order = np.argpartition(rng.random((200, len(mass))), total_lr, axis=1)[:, :total_lr]
                tail += int((mass[order].sum(1) >= observed).sum())
            rows.append({"tissue": dataset, "model": model, "n_features": len(mass), "n_lr": total_lr,
                         "lr_mass": observed, "lr_base_rate": rate, "lr_enrichment": observed / rate,
                         "permutation_p_upper": (tail + 1) / (trials + 1), "n_permutations": trials})
    pd.DataFrame(rows).to_csv(RUN / "lr_enrichment_reference.csv", index=False)


def main():
    RUN.mkdir(exist_ok=True, parents=True)
    records, guides = freeze_cohort()
    lr_reference()
    locks = lock_hippocampus()
    (RUN / "hippocampus_lock_snapshot.json").write_text(json.dumps(locks, indent=2) + "\n", encoding="utf-8")
    ledger = json.loads(Path("outputs/compute_ledger.json").read_text(encoding="utf-8"))
    report = {"n_panel_genes": 2787, "n_exact_matched_centers": 602, "n_scored_high_loci": len(guides),
              "mice": records, "hippocampus_lock_count": len(locks),
              "prior_wallet_billed_usd": ledger["cumulative_provider_billed_usd"],
              "prior_conservative_reserve_usd": ledger["cumulative_gpu_cost_usd"],
              "notes": "The 602 centers span three mice and include NTC and centering-family controls. A primary M003-only run scores only its documented subset; all 602 require mouse-rotated predictions.",
              "pod_created": False}
    (RUN / "local_preflight.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
