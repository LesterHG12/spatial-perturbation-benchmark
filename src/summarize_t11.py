"""Assemble the second ablation step and measure the Phase 4 spectral hypothesis."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase2_runtime import save_json
from src.t10_cis_pilot import METHOD
from src.t11_models import MODELS


def summarize(run_dir):
    scores, spectra = [], []
    for model in MODELS:
        base = run_dir / model
        audit = json.loads((base / "evaluation_audit.json").read_text())
        table = pd.read_csv(base / "scores.csv")
        assert len(table) == 68 and table.model.eq(model).all()
        table["selected_trial"] = audit["selected_trial"]
        scores.append(table)
        spectral = pd.read_csv(base / "spectral.csv").rename(columns={"model": "variant"})
        spectral["model"] = model
        spectra.append(spectral)
    table = pd.concat(scores, ignore_index=True)
    measurements = pd.concat(spectra, ignore_index=True)
    table = table.merge(
        measurements, on=["model", "variant", "intervention", "locus", "receiver_pool"],
        how="left", validate="one_to_one",
    )
    assert table["macro_energy_fraction"].notna().all()
    keys = ["model", "intervention", "locus", "receiver_pool", "scope", "directed_tcis_supported"]
    vanilla = table[table.variant.eq("vanilla")].set_index(keys)
    fixed = table[table.variant.eq("deconfounded")].set_index(keys)
    assert vanilla.index.is_unique and fixed.index.is_unique
    assert set(fixed.index) == set(vanilla.index)
    paired = fixed.join(vanilla[["macro_energy_fraction", "centered_macro_energy_fraction",
                                 "zero_shift", "ceiling_normalized_score"]].add_prefix("vanilla_"))
    paired = paired.reset_index()
    paired["eta_gain_percentage_points"] = 100 * (
        paired.ceiling_normalized_score - paired.vanilla_ceiling_normalized_score
    )
    composite = paired[paired.intervention.eq(METHOD) & paired.scope.eq("primary_high")]
    expected = len(MODELS) * 12
    assert len(composite) == expected
    comparable = ~(composite.zero_shift | composite.vanilla_zero_shift)
    valid = composite[comparable]
    pre = float(valid.vanilla_macro_energy_fraction.mean()) if len(valid) else None
    post = float(valid.macro_energy_fraction.mean()) if len(valid) else None
    passed = len(valid) == expected and pre > 0 and post < 0.5 * pre
    primary_supported = composite[composite.directed_tcis_supported]
    assert set(primary_supported.locus) == {"Srf"}
    report = {
        "task": "T11", "gate_passed": passed, "vanilla_rho_macro": pre, "post_fix_rho_macro": post,
        "threshold": "post_fix_rho_macro < 0.5 * vanilla_rho_macro",
        "gate_scope": "all primary model/locus pairs, paired T10 sender intervention with hard zero for unsupported loci",
        "rho_macro_definition": "mean uncentered macro RFF energy fraction from T08 on identical receiver instances",
        "n_comparable_pairs": len(valid), "n_expected_pairs": expected,
        "mean_primary_eta_gain_percentage_points": float(composite.eta_gain_percentage_points.mean()),
        "mean_directed_primary_eta_gain_percentage_points": float(primary_supported.eta_gain_percentage_points.mean()),
        "directed_primary_loci": ["Srf"], "directed_supplementary_loci": ["Olig2"],
        "zero_shift_policy": "gate is unevaluable if any primary pair lacks nonzero shifts",
        "raw_coordinates_used_by_model": False,
    }
    assert np.isfinite(table.loc[table.scope.eq("primary_high"), "ceiling_normalized_score"]).all()
    table.to_parquet(run_dir / "ablation_step2_deconfound.parquet", index=False)
    paired.to_csv(run_dir / "paired_comparisons.csv", index=False)
    save_json(run_dir / "t11_gate.json", report)
    print(primary_supported[["model", "locus", "vanilla_macro_energy_fraction", "macro_energy_fraction",
                            "eta_gain_percentage_points"]].to_string(index=False), flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--enforce-gate", action="store_true")
    args = parser.parse_args()
    passed = summarize(args.run_dir)
    if args.enforce_gate:
        assert passed, "T11 macro drift gate failed. Signed results are saved."
