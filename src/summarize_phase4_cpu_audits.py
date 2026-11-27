"""Summarize paired CPU checkpoint replays and the corrected T11 gate."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.center_spectral_null import OUTPUT
from src.phase2_runtime import save_json
from src.t10_broad_cis import METHOD
from src.t10_cis_pilot import METHOD as PILOT
from src.t11_models import MODELS

OFFICIAL = Path("outputs/phase4_cpu_t11")
SPECTRAL_MEASURES = ["centered_macro_energy_fraction", "rho_macro_null", "rho_macro_excess",
                     "zero_or_saturated", "n_centers", "macro_rank"]


def pair_spectra(table):
    key = ["model", "locus", "receiver_pool"]
    before = table[table.variant == "vanilla"].set_index(key)[SPECTRAL_MEASURES]
    after = table[table.variant == "deconfounded"].set_index(key)[SPECTRAL_MEASURES]
    assert set(before.index) == set(after.index)
    pairs = before.join(after, lsuffix="_vanilla", rsuffix="_t11", validate="one_to_one").reset_index()
    for k in ("n_centers", "macro_rank", "zero_or_saturated"):
        np.testing.assert_array_equal(pairs[k + "_vanilla"], pairs[k + "_t11"])
    for arm in ("vanilla", "t11"):
        pairs[f"rho_macro_exact_null_{arm}"] = pairs[f"macro_rank_{arm}"] / (pairs[f"n_centers_{arm}"] - 1)
        pairs[f"rho_macro_exact_excess_{arm}"] = pairs[f"centered_macro_energy_fraction_{arm}"] - pairs[
            f"rho_macro_exact_null_{arm}"
        ]
    return pairs


def exact_null_check(pairs):
    before = pairs.rho_macro_exact_excess_vanilla.mean()
    after = pairs.rho_macro_exact_excess_t11.mean()
    return {"expected_null": "rank / (n_centers - 1)", "vanilla_excess": before, "t11_excess": after,
            "relative_excess_reduction": 1. - after / before if before > 0 else None,
            "threshold_met": bool(before > 0 and after < .5 * before)}


def summarize():
    manifest = json.loads(Path("outputs/primary_evaluation_loci.json").read_text())
    loci = manifest["high_loci"]
    key = ["variant", "intervention", "locus", "receiver_pool"]
    scores, spectra, times = [], [], {}
    for model in MODELS:
        directory = OUTPUT / model
        saved = pd.read_csv(directory / "scores.csv").set_index(key)
        original = pd.read_csv(OFFICIAL / model / "scores.csv").set_index(key)
        replay = saved.loc[original.index, "spearman_de_weighted"]
        np.testing.assert_allclose(replay, original.spearman_de_weighted, atol=2e-5, rtol=0)
        scores.append(saved.reset_index())
        spectra.append(pd.read_csv(directory / "center_spectral.csv"))
        run = json.loads((directory / "evaluation_audit.json").read_text())
        times[model] = {k: run[k] for k in ("forward_seconds", "elapsed_seconds")}
    trans = pd.concat(scores, ignore_index=True)
    id_cols = ["model", "variant", "locus", "receiver_pool", "scope"]
    fields = ["spearman_de_weighted", "ceiling_normalized_score"]
    paired = trans[trans.intervention == METHOD].set_index(id_cols)[fields].add_prefix("broad_")
    for method, label in [("hard_zero", "hard_zero"), (PILOT, "pilot")]:
        normal = trans[trans.intervention == method].set_index(id_cols)[fields].add_prefix(label + "_")
        paired = paired.join(normal, validate="one_to_one")
        paired[label + "_delta_eta_pp"] = 100 * (
            paired.broad_ceiling_normalized_score - paired[label + "_ceiling_normalized_score"]
        )
    paired = paired.reset_index()
    paired.to_csv(OUTPUT / "t10_broad_trans_pairs.csv", index=False)
    primary_trans = paired[paired.scope == "primary_high"]
    assert len(primary_trans) == len(MODELS) * 2 * len(loci)
    summary = primary_trans.groupby(["model", "variant"]).agg(
        n_primary_loci=("locus", "size"),
        rho_hard_zero=("hard_zero_spearman_de_weighted", "mean"),
        rho_broad=("broad_spearman_de_weighted", "mean"),
        eta_hard_zero=("hard_zero_ceiling_normalized_score", "mean"),
        eta_pilot=("pilot_ceiling_normalized_score", "mean"),
        eta_broad=("broad_ceiling_normalized_score", "mean"),
        gain_vs_zero_pp=("hard_zero_delta_eta_pp", "mean"),
        gain_vs_pilot_pp=("pilot_delta_eta_pp", "mean"),
    )
    summary.to_csv(OUTPUT / "t10_broad_trans_summary.csv")

    spec = pd.concat(spectra, ignore_index=True)
    spec.to_csv(OUTPUT / "t11_center_null_all.csv", index=False)
    pilot = spec[(spec.locus.isin(loci)) & (spec.intervention == PILOT)]
    points = pair_spectra(pilot)
    assert len(points) == len(MODELS) * len(loci)
    valid = ~(points.zero_or_saturated_vanilla | points.zero_or_saturated_t11)
    points.to_csv(OUTPUT / "t11_center_null_pairs.csv", index=False)
    columns = [f"{k}_{arm}" for k in SPECTRAL_MEASURES[:3] for arm in ["vanilla", "t11"]]
    aggregates = points.loc[valid].groupby("model")[columns].mean()
    aggregates["informative_loci"] = points.loc[valid].groupby("model").size()
    aggregates.to_csv(OUTPUT / "t11_center_null_summary.csv")
    mean = points.loc[valid, columns].mean().to_dict()
    x, y = mean["rho_macro_excess_vanilla"], mean["rho_macro_excess_t11"]
    meets_threshold = bool(x > 0 and y < .5 * x)
    verdict = (
        "passes" if valid.all() and meets_threshold
        else "inconclusive_all_loci; threshold met in informative subset" if meets_threshold
        else "fails on informative subset; full cohort includes saturated loci"
    )
    capped = pair_spectra(pd.concat([
        pd.read_csv(OUTPUT / "small_ring_null" / model / "center_spectral.csv") for model in MODELS
    ], ignore_index=True))
    key = ["model", "locus", "receiver_pool"]
    assert set(map(tuple, capped[key].to_numpy())) == set(map(tuple, points.loc[~valid, key].to_numpy()))
    assert not capped.zero_or_saturated_vanilla.any() and not capped.zero_or_saturated_t11.any()
    all_pairs = pd.concat([points.loc[valid].assign(rank_capped=False), capped.assign(rank_capped=True)])
    all_pairs.to_csv(OUTPUT / "t11_center_null_including_capped_pairs.csv", index=False)
    all_means = all_pairs[columns].mean().to_dict()
    a, b = all_means["rho_macro_excess_vanilla"], all_means["rho_macro_excess_t11"]
    save_json(OUTPUT / "t11_null_corrected_gate.json", {
        "assessment": verdict,
        "n_informative_pairs": int(valid.sum()), "n_expected_pairs": len(points),
        "saturated_loci": sorted(points.loc[~valid, "locus"].unique()),
        "threshold_met_on_informative_pairs": meets_threshold,
        "informative_pair_means": mean,
        "relative_excess_reduction": float(1 - y / x) if x > 0 else None,
        "informative_pair_exact_null_cross_check": exact_null_check(points.loc[valid]),
        "rule": "Require positive baseline mean excess and post-fix mean excess below 0.5 times baseline on all primary model/locus pairs.",
        "estimand": "equal-weight mean of ring-mean responses at center coordinates; 200 coordinate-label permutations preserve each ring and its response; macro intercept removed",
        "saturation": "When macro rank = n_centers - 1, every nonzero response yields observed = null = 1 regardless of arrangement; excluded from informative gate analysis.",
        "full_cohort_rank_capped_sensitivity": {
            "strategy": "Four highest-singular-value macro directions for saturated loci; original 16-direction cap elsewhere.",
            "n_pairs": len(all_pairs), "means": all_means,
            "relative_excess_reduction": float(1 - b / a) if a > 0 else None,
            "threshold_met": bool(a > 0 and b < .5 * a),
            "exact_null_cross_check": exact_null_check(all_pairs),
        },
        "historical_receiver_level_gate": json.loads((OFFICIAL / "t11_gate.json").read_text()),
        "cpu_replay_timing": times,
    })
    print(summary.to_string(), flush=True)
    print(aggregates.to_string(), flush=True)
    print(f"Corrected gate: {verdict} ({int(valid.sum())}/{len(points)} informative pairs)", flush=True)


if __name__ == "__main__":
    summarize()
