"""Reconcile saved T04/T06/T07 scores and decompose high hard-zero recovery."""
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd

from src.ceiling_data import PoolData
from src.center_spectral_null import MOUSE, OUTPUT
from src.t06_score_benchmark import NULL_MODELS, score_correlation
from src.t11_models import MODELS
from src.trans_pools import systema

OFFICIAL = Path("outputs/phase4_cpu_t11")


def run():
    manifest = json.loads(Path("outputs/primary_evaluation_loci.json").read_text())
    loci = manifest["high_loci"]
    columns = ["locus", "model", "intervention", "receiver_pool", "spearman_de_weighted",
               "ceiling_normalized_score", "r_ceil_full"]
    t06 = pd.read_csv("outputs/phase2_zero_shot_metrics.csv").query(
        "evaluation_scope == 'primary_high' and intervention == 'hard_zero'"
    )
    t06 = t06[t06.model.isin((*NULL_MODELS, "vanilla_cellina", "vanilla_cellina_gat"))]
    t07 = pd.read_csv("outputs/phase3_oracle_cis_results.csv").query("evaluation_scope == 'primary_high'")
    parts = [t06[columns].assign(cohort="all-animal LOMO"),
             t07[t07.intervention.isin(["oracle_full", "oracle_secretome_surfaceome"])][columns].assign(
                 cohort="Mouse 2 oracle diagnostic",
             )]
    phase4, spectra = [], []
    for model in MODELS:
        table = pd.read_csv(OFFICIAL / model / "scores.csv")
        phase4.append(table)
        vanilla = table.query("scope == 'primary_high' and variant == 'vanilla' and intervention == 'hard_zero'")
        parts.append(vanilla[columns].assign(cohort="Mouse 2 saved checkpoints"))
        spectrum = pd.read_csv(OFFICIAL / model / "spectral.csv").rename(columns={"model": "variant"})
        spectrum["model"] = model
        spectrum["rms_per_receiver"] = np.sqrt(spectrum.total_energy / spectrum.n_receiver_instances)
        spectra.append(spectrum)
    comparison = pd.concat(parts, ignore_index=True)
    assert comparison.groupby(["cohort", "model", "intervention"]).locus.nunique().eq(12).all()
    norm = pd.Series({row["locus"]: np.sqrt(row["rho_full"]) for row in manifest["primary_evaluation"]})
    np.testing.assert_allclose(comparison.r_ceil_full, comparison.locus.map(norm))
    np.testing.assert_allclose(comparison.ceiling_normalized_score,
                               comparison.spearman_de_weighted / comparison.r_ceil_full, atol=1e-12)
    with h5py.File("outputs/phase2_counterfactual_signatures.h5") as predictions:
        for model in NULL_MODELS:
            for pool in ("All", "Neuronal", "Glial"):
                assert not np.any(predictions[f"{model}/hard_zero/{pool}/log2fc_systema"][:])
    assert (comparison.loc[comparison.model.isin(NULL_MODELS), "spearman_de_weighted"] == 0).all()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT / "audit_a_comparison.csv", index=False)
    comparison["rho / eta"] = comparison.apply(
        lambda r: f"{r.spearman_de_weighted:+.3f} / {r.ceiling_normalized_score:+.3f}", axis=1,
    )
    tables = []
    for cohort, frame in comparison.groupby("cohort", sort=False):
        compact = frame.pivot(index="locus", columns=["model", "intervention"], values="rho / eta").loc[loci]
        tables.append(f"{cohort} (DE-weighted rho / eta)\n{compact.to_string()}")
    (OUTPUT / "audit_a_comparison.txt").write_text("\n\n".join(tables) + "\n", encoding="utf-8")
    print("\n\n".join(tables), flush=True)

    spectral = pd.concat(spectra, ignore_index=True)
    spectral.to_csv(OUTPUT / "audit_a_energy.csv", index=False)
    ranges = spectral[spectral.locus.isin(loci)].groupby(["variant", "intervention", "model"]).agg(
        energy_min=("total_energy", "min"), energy_max=("total_energy", "max"),
        energy_median=("total_energy", "median"), rms_median=("rms_per_receiver", "median"),
    )
    ranges.to_csv(OUTPUT / "audit_a_energy_ranges.csv")
    scores = pd.concat(phase4, ignore_index=True)
    examples = scores[scores.locus.isin(["Fasn", "Ndufaf2", "Rraga"]) & scores.intervention.eq("hard_zero")].copy()
    panels = pd.read_csv("outputs/t03_discovery_gene_panels.csv")
    diagnostics = []
    with h5py.File("outputs/phase1_center_trans_profiles.h5") as profiles:
        genes = pd.Index(ad.io.read_elem(profiles["genes"]).astype(str))
        targets = ad.io.read_elem(profiles["loci"]).astype(str)
        target_ids = np.flatnonzero(targets != "safe_harbour_ntc")
        ntc = int(np.flatnonzero(targets == "safe_harbour_ntc")[0])
        for pool in examples.receiver_pool.unique():
            pool_data = PoolData(profiles, pool, targets)
            truth, _, _ = pool_data.aggregate(np.flatnonzero(pool_data.group_mouse == MOUSE))
            centered = systema(truth, target_ids, ntc)
            for model in MODELS:
                with np.load(OFFICIAL / model / "pooled_predictions.npz") as saved:
                    np.testing.assert_array_equal(saved["genes"], genes)
                    np.testing.assert_array_equal(saved["loci"], targets)
                    for record in examples[(examples.model == model) & (examples.receiver_pool == pool)].itertuples():
                        raw = saved[f"{record.variant}/hard_zero/{pool}"]
                        pred = systema(raw, target_ids, ntc)
                        i = int(np.flatnonzero(targets == record.locus)[0])
                        settings = panels[(panels.locus == record.locus) & (panels.receiver_pool == pool)]
                        weighted = []
                        for panel in settings.itertuples():
                            idx = genes.get_indexer(panel.genes.split(";"))
                            weighted.append(score_correlation(centered[i, idx], pred[i, idx],
                                                               np.asarray(json.loads(panel.gene_weights)))[0])
                        np.testing.assert_allclose(record.spearman_de_weighted, np.mean(weighted), atol=2e-5)
                        diagnostics.append({
                            "index": record.Index,
                            "raw_all_gene_uncentered_spearman": score_correlation(truth[i], raw[i])[0],
                            "systema_all_gene_spearman": score_correlation(centered[i], pred[i])[0],
                            "discovery_panels": len(settings),
                            "discovery_panels_including_mouse2": int(settings.discovery_groups.str.contains(MOUSE).sum()),
                        })
    examples = examples.join(pd.DataFrame(diagnostics).set_index("index"), validate="one_to_one")
    examples.to_csv(OUTPUT / "audit_a_hard_zero_examples.csv", index=False)


if __name__ == "__main__":
    run()
