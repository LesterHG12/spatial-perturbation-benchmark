"""Summarize the clean-control screen and paired T11 benchmark replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase2_runtime import save_json
from src.t10_cis_pilot import METHOD
from src.t11_models import MODELS


def summarize(root, official):
    keys = ["intervention", "locus", "receiver_pool"]
    measures = ["macro_energy_fraction", "centered_macro_energy_fraction", "total_energy",
                "ceiling_normalized_score", "zero_shift"]
    pairs, report = [], []
    for model in MODELS:
        path = root / model
        validation = json.loads((path / "validation_audit.json").read_text())
        row = {"model": model, "clean_validation": validation["baseline"],
               "clean_selected": validation["selected"]}
        report.append(row)
        if validation["selected"] is None:
            continue
        benchmark = path / "benchmark"
        audit = json.loads((benchmark / "evaluation_audit.json").read_text())
        assert audit["projection_sha256"] == validation["projection_sha256"]
        spectra = pd.read_csv(benchmark / "spectral.csv").rename(columns={"model": "variant"})
        outcome = pd.read_csv(benchmark / "scores.csv").merge(
            spectra, on=["variant", *keys], validate="one_to_one",
        )
        vanilla = outcome[outcome.variant.eq("vanilla")].set_index(keys)
        projected = outcome[outcome.variant.eq("response_projection")].set_index(keys)
        np.testing.assert_array_equal(vanilla.index, projected.index)
        previous = pd.read_csv(official / model / "scores.csv")
        previous = previous[previous.variant.eq("vanilla")].set_index(keys).loc[vanilla.index]
        np.testing.assert_allclose(vanilla.spearman_de_weighted, previous.spearman_de_weighted,
                                   atol=2e-5, rtol=0.)
        previous = pd.read_csv(official / model / "spectral.csv")
        previous = previous[previous.model.eq("vanilla")].set_index(keys).loc[vanilla.index]
        np.testing.assert_allclose(vanilla.macro_energy_fraction, previous.macro_energy_fraction,
                                   atol=2e-5, rtol=0.)
        paired = projected[["model", "scope", *measures]].join(vanilla[measures].add_prefix("vanilla_")).reset_index()
        paired["delta_eta_pp"] = 100 * (paired.ceiling_normalized_score - paired.vanilla_ceiling_normalized_score)
        paired["rms_ratio"] = np.sqrt(paired.total_energy / paired.vanilla_total_energy.replace(0, np.nan))
        pairs.append(paired)
        primary = paired[paired.scope.eq("primary_high") & paired.intervention.eq(METHOD)]
        assert len(primary) == 12
        row["benchmark"] = {
            "n_primary_loci": len(primary),
            "n_comparable": int((~(primary.zero_shift | primary.vanilla_zero_shift)).sum()),
            "vanilla_macro_fraction": primary.vanilla_macro_energy_fraction.mean(),
            "projected_macro_fraction": primary.macro_energy_fraction.mean(),
            "vanilla_centered_macro_fraction": primary.vanilla_centered_macro_energy_fraction.mean(),
            "projected_centered_macro_fraction": primary.centered_macro_energy_fraction.mean(),
            "median_per_locus_rms_ratio": primary.rms_ratio.median(),
            "mean_delta_eta_pp": primary.delta_eta_pp.mean(),
            "srf_delta_eta_pp": primary.loc[primary.locus.eq("Srf"), "delta_eta_pp"].item(),
        }
    if pairs:
        pd.concat(pairs, ignore_index=True).to_csv(root / "benchmark_pairs.csv", index=False)
    save_json(root / "summary.json", {
        "scope": "Exploratory comparison on the previously evaluated perturbation cohort.",
        "original_t11": json.loads((official / "t11_gate.json").read_text()),
        "architectures": report,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/t11_response_projection"))
    parser.add_argument("--official", type=Path, default=Path("outputs/phase4_cpu_t11"))
    args = parser.parse_args()
    summarize(args.output, args.official)
