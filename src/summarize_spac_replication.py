"""Verify and summarize the SPAC-seq reference estimates and frozen transfer."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase2_runtime import save_json
from src.spac_frozen_benchmark import ANCHOR_MOUSE, METHODS, NULLS
from src.spac_replication import OUT
from src.t11_models import MODELS

METRICS = ["de_weighted_primary", "all_gene_systema_rho", "out_of_mouse_de_rho", "pct_ceiling_recovered"]
PHASE4 = Path("outputs/phase4_final/phase4_completion_audit.json")


def main():
    estimates = pd.read_csv(OUT / "split_half_ceiling.csv")
    ceiling = estimates.query("receiver_pool == 'All'").set_index("locus")
    primary = set(ceiling.index[ceiling.high])
    gate = json.loads((OUT / "phase1_gate.json").read_text())
    assert gate["passed"] and len(set(estimates.loc[estimates.high, "locus"])) == gate["n_high_loci"]
    raw, audit, reference = [], [], None
    for model in MODELS:
        fold = pd.read_csv(OUT / f"{model}_transport.csv")
        with np.load(OUT / f"{model}_transport_profiles.npz", allow_pickle=False) as payload:
            if reference is None:
                reference = {key: payload[key] for key in ("genes", "loci", "matched_centers", "truth")}
            for key in reference:
                np.testing.assert_array_equal(reference[key], payload[key])
        result = fold[fold.model.eq(model)]
        assert set(result.intervention) == set(METHODS)
        assert set(result.heldout_mouse) == {ANCHOR_MOUSE}
        assert set(result.loc[result.lung_high_tier, "locus"]) == primary
        assert all(set(part.locus) == set(ceiling.index) for _, part in result.groupby("intervention"))
        assert not fold.duplicated(["model", "intervention", "locus"]).any()
        raw.append(fold)
        audit.append(json.loads((OUT / f"{model}_transport_audit.json").read_text()))
    full = pd.concat(raw, ignore_index=True)
    assert np.isfinite(full[METRICS[:3]].to_numpy()).all()
    np.testing.assert_allclose(full[METRICS[:3]].abs().clip(upper=1), full[METRICS[:3]].abs())
    assert set(full.loc[full.model.eq("t04_baseline"), "intervention"]) == set(NULLS)
    assert (full.loc[full.model.eq("t04_baseline"), METRICS[:3]] == 0).all().all()
    common_available = set.intersection(*[
        set(full.loc[full.model.eq(model) & full.target_available_in_checkpoint, "locus"]) for model in MODELS
    ])
    common_lr = set.intersection(*[
        set(full.loc[full.model.eq(model) & full.target_exposed_by_lr_mask, "locus"]) for model in MODELS
    ])
    groups = {"all_estimable": full, "high_tier": full[full.lung_high_tier],
              "high_and_addressable": full[full.lung_high_tier & full.locus.isin(common_available)],
              "high_and_lr_exposed": full[full.lung_high_tier & full.locus.isin(common_lr)]}
    summary = []
    for label, group in groups.items():
        table = group.groupby(["model", "intervention"]).agg(n_loci=("locus", "size"), **{
            metric: (metric, "mean") for metric in METRICS
        }).reset_index()
        summary.append(table.assign(analysis_subset=label))
    summary = pd.concat(summary, ignore_index=True)
    summary.to_csv(OUT / "transport_summary.csv", index=False)
    full["scope"] = "frozen_checkpoint_transport_diagnostic"
    full["common_modeled_target"] = full.locus.isin(common_available)
    full["common_lr_exposed_target"] = full.locus.isin(common_lr)
    full.to_parquet("results/spac_seq_replication.parquet", index=False)
    full.to_csv(OUT / "transport_all_models.csv", index=False)
    route = {
        "status": "matched_lung_reference_and_frozen_transfer_complete",
        "scope": "SPAC-seq lung metastasis, three-mouse matched and split-half reference; frozen transfer on M003",
        "phase1_gate_passed": True,
        "n_estimable_loci": gate["n_estimable_distinct_loci"],
        "n_high_loci_any_estimable_pool": gate["n_high_loci"],
        "n_high_loci_all_receiver_pool": len(primary),
        "n_high_common_checkpoint_targets": len(primary & common_available),
        "n_high_common_lr_exposed_targets": len(primary & common_lr),
        "locked_t10_overlap": audit[0]["locked_t10_overlap"],
        "full_within_tissue_ladder_complete": False,
        "open_stages": {
            "T02": "Secondary-cohort cis QC and multi-ring comparisons beyond the primary 15-NN graph remain open.",
            "T08_T09": "The lung cohort has no model-specific spectral or Jacobian audit.",
            "T10": "No shared target loci between the locked hippocampal T10 fits and the SPAC-seq lung guide library.",
            "T11_T12b": "Lung-specific macro conditioning and LR adapter checkpoints are absent.",
            "CONCERT": "No same-cohort supervised checkpoint. The checked-in CONCERT benchmark documents five sections and provides weights upon request.",
        },
        "immune_ceiling": "Unavailable because M002 has zero NTC-only centers meeting the immune receiver support rule.",
        "independent_panel": "M001/M002 discovery, M003 evaluation; expressed shared genes defined on M001/M002 discovery profiles.",
        "panel_weighting": "Weighted and unweighted DE scores use the same independent lung discovery panel. The hippocampal continuity panel has no role in these estimates.",
        "ceiling_comparability": "Percentages use the complete lung All-pool ceiling; the transport evaluation caps the number of matched centers per locus.",
        "artifact": "results/spac_seq_replication.parquet",
        "timings": audit,
    }
    followup_path = OUT / "cpu_followup" / "followup_audit.json"
    if followup_path.is_file():
        from src.summarize_spac_followup import attach_followup

        attach_followup(route, json.loads(followup_path.read_text(encoding="utf-8")))
    save_json(OUT / "completion_audit.json", route)
    if PHASE4.exists():
        phase4 = json.loads(PHASE4.read_text())
        phase4["cross_tissue_replication"] = {
            "status": route["status"], "expected_path": "data/raw/spac_seq.h5ad",
            "audit_path": str((OUT / "completion_audit.json").as_posix()),
            "full_within_tissue_ladder_complete": False, "covered_by_hippocampal_contract": False,
        }
        save_json(PHASE4, phase4)
    print(summary.query("analysis_subset == 'high_and_addressable'").to_string(index=False), flush=True)
    print(f"Verified {len(full):,} rows and {len(primary & common_available)} shared checkpoint-addressable high-tier loci.",
          flush=True)


if __name__ == "__main__":
    main()
