"""Validate and apply the two covered T10 pilot fits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

METHOD = "tcis_collectri_pilot"
PANEL_SHA256 = "f9ff463bf56d6562c717ab1079d1819ae96b9a756268dd6ba7b02daf5672db13"
COVERED_LOCI = {"Olig2", "Srf"}
SANITY_LOCUS = "Srf"


def validate_pilot_fit(folder):
    panel_path = folder / "t10_denoised_training_panel.npz"
    fit_dir = folder / "pilot_results"
    report = json.loads((fit_dir / "t10_pilot_audit.json").read_text())
    with panel_path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    assert digest == report["input_sha256"] == PANEL_SHA256
    assert report["heldout_mouse"] == "GSM9659883"
    assert report["n_cells"] == 96300 and report["n_fitted_genes"] == 38
    with np.load(panel_path, allow_pickle=False) as panel:
        allowed = set(zip(panel["sources"], panel["targets"]))
        modeled_lr = set(panel["gene_names"][panel["ligand_receptor"]])
        all_loci = set(panel["all_loci"])
    shifts = pd.read_csv(fit_dir / "t10_supported_cis_shifts.csv")
    assert set(shifts.source) == COVERED_LOCI and not shifts.duplicated(["source", "target"]).any()
    assert set(zip(shifts.source, shifts.target)) == {edge for edge in allowed if edge[1] != "Plg"}
    assert np.isfinite(shifts.predicted_log1p_shift_from_mean).all()
    assert shifts.source_lower_tail.eq(0).all(), "The cached hard-zero comparison requires the same target dose"
    is_lr = shifts.target.isin(modeled_lr)
    srf_lr_shift = shifts.loc[is_lr & shifts.source.eq(SANITY_LOCUS), "predicted_log1p_shift_from_mean"]
    shift_norm = float(np.linalg.norm(srf_lr_shift))
    assert np.isfinite(shift_norm) and shift_norm > 0, "Srf must shift at least one modeled downstream LR feature"
    reported = next(row for row in report["per_locus"] if row["locus"] == SANITY_LOCUS)
    np.testing.assert_allclose(shift_norm, reported["lr_shift_l2"], rtol=1e-10, atol=0)
    return shifts, {
        "sanity_gate_locus": SANITY_LOCUS,
        "sanity_gate_passed": True,
        "srf_downstream_lr_shift_l2": shift_norm,
        "n_srf_fitted_lr_targets": len(srf_lr_shift),
        "fitted_loci": sorted(COVERED_LOCI),
        "non_estimable_loci": sorted(all_loci - COVERED_LOCI),
        "pilot_panel_sha256": digest,
    }


def pilot_sender_states(data, labels, wt, folder):
    assert data.heldout == "GSM9659883"
    shifts, fit_audit = validate_pilot_fit(folder)
    positions = {gene: index for index, gene in enumerate(data.genes[data.full_indices])}
    state = wt.clone()
    for locus, group in shifts.groupby("source"):
        rows = torch.as_tensor(np.flatnonzero(labels == locus), device=data.device, dtype=torch.long)
        columns = torch.as_tensor([positions[gene] for gene in group.target], device=data.device)
        change = torch.as_tensor(group.predicted_log1p_shift_from_mean.to_numpy(copy=True), device=data.device, dtype=wt.dtype)
        selected = wt.index_select(0, rows)
        lognorm = torch.log1p(selected.index_select(1, columns))
        selected.index_copy_(1, columns, torch.expm1((lognorm + change).clamp_min(0)))
        selected[:, positions[locus]] = 0
        state.index_copy_(0, rows, selected)
    return {METHOD: state}, {
        "edited_expression_used_as_sender_input": False,
        "scope": "restricted-panel pilot, excluded loci are non-estimable",
        "shift_application": "fitted change from the training mean added to matched sender log1p profiles, then clipped at zero",
        "source_lower_tail": 0,
        **fit_audit,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    _, audit = validate_pilot_fit(args.fit_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)
