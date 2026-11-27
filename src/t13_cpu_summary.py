"""Assemble the hippocampal ablation ladder, independent metrics and correlations."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.phase2_runtime import save_json
from src.phase4_metrics import METRICS, OUT, Scorer
from src.t11_models import MODELS, sha256
from src.t12_cpu_benchmark import FIT, FULL, HARD, METHOD, SECRET, T10_ROOT
from src.trans_pools import RECEIVER_POOLS

STAGES = ("0_Vanilla_Observational", "1_Plus_T_cis", "2_Plus_Macro_Deconfounding",
          "3_Plus_Biophysical_LR_Bottleneck", "4_Oracle_Cis_Upper_Bound")
ARMS = ["Vanilla", "T_cis", "T11", "T12a", "T12b", "Oracle Full", "Oracle Secretome"]
T10_LOCK = {
    FIT: "b5923f8751ceea2dd1a46ea389735237411df0976090b55cb1c06c73e03b6c21",
    T10_ROOT / "t10_cis_validation.csv": "9521c105d820189ed30c26fe4788a40db9f1fb37e6274b4e37a05bf9b748100d",
    T10_ROOT / "t10_broad_trans_pairs.csv": "0f9f1285fd490e79d02710d3fb44c17d613615e445bed468ffba5935519a9664",
    Path("outputs/phase4_colab/pilot_results/t10_pilot_fit.npz"):
        "65c8dc3871e1be1a53922a156a7efc3c263dced9f9ed63dae13d18b165284e25",
}


def gather(scorer):
    frames = []
    for model in MODELS:
        existing = T10_ROOT / model
        old = pd.read_csv(existing / "scores.csv")
        with np.load(existing / "pooled_predictions.npz", allow_pickle=False) as profiles:
            np.testing.assert_array_equal(profiles["genes"], scorer.genes)
            for index, (backbone, state) in enumerate([("vanilla", HARD), ("vanilla", METHOD), ("deconfounded", METHOD)]):
                raw = {p: profiles[f"{backbone}/{state}/{p}"] for p in RECEIVER_POOLS}
                rows = pd.DataFrame(scorer.score(raw, model=model, mode="saved",
                                                 backbone="t11" if backbone == "deconfounded" else backbone,
                                                 intervention=state, arm=ARMS[index], stage=STAGES[index],
                                                 main_ladder=True))
                saved = old[(old.variant == backbone) & (old.intervention == state)].set_index("locus")
                # The saved pooled LFC packet is float32; a few near tied ranks can change.
                max_error = float(np.abs(rows.de_weighted_primary - rows.locus.map(saved.spearman_de_weighted)).max())
                assert max_error < .002, (model, state, max_error)
                rows["de_weighted_primary"] = rows.locus.map(saved.spearman_de_weighted)
                rows["pct_ceiling_recovered"] = 100 * rows.de_weighted_primary / rows.r_ceil_full
                rows["recomputed_frozen_rho_max_error"] = max_error
                frames.append(rows)
        t12 = pd.read_csv(OUT / model / "t12_scores.csv")
        t12["stage"] = np.where(t12["mode"].eq("oracle"), STAGES[4], STAGES[3])
        names = {"mask": "T12a", "adapter": "T12b"}
        t12["arm"] = [names[mode] if mode in names else ("Oracle Full" if name == FULL else "Oracle Secretome")
                      for mode, name in zip(t12["mode"], t12.intervention)]
        t12["main_ladder"] = t12["mode"].eq("oracle") | (t12.backbone.eq("t11") & t12.intervention.eq(METHOD))
        frames.append(t12)
    all_scores = pd.concat(frames, ignore_index=True)
    all_scores["uses_edited_center_rna"] = all_scores.intervention.isin([FULL, SECRET])
    all_scores["primary_evaluation_loci"] = json.dumps(scorer.manifest["high_loci"])
    all_scores["supplementary_loci"] = json.dumps(scorer.manifest["all_loci"])
    return all_scores


def identify(scores):
    base = pd.read_csv("outputs/phase4_identifiability_score.csv")
    frame = scores[scores.main_ladder & scores.arm.isin(["Vanilla", "Oracle Full", "Oracle Secretome"])]
    pivot = frame.groupby(["locus", "arm"])[list(METRICS)].mean().unstack()
    observations, columns = [], {}
    for metric in METRICS:
        series = {"naive": pivot[metric]["Vanilla"],
                  "oracle_full_gap": pivot[metric]["Oracle Full"] - pivot[metric]["Vanilla"],
                  "oracle_secretome_gap": pivot[metric]["Oracle Secretome"] - pivot[metric]["Vanilla"]}
        for endpoint, target in series.items():
            columns[f"{endpoint}_{metric}"] = base.locus.map(target)
            for predictor in ("I_g", "I_g_regulon_sensitivity"):
                x, y = base[predictor], base.locus.map(target)
                assert len(x) == 17 and np.isfinite(y).all()
                rank, linear = spearmanr(x, y), pearsonr(x, y)
                observations.append({"predictor": predictor, "endpoint": endpoint, "metric": metric, "n_loci": len(x),
                                     "spearman": rank.statistic, "spearman_p": rank.pvalue,
                                     "pearson": linear.statistic, "pearson_p": linear.pvalue})
    report = base.assign(**columns)
    report.to_csv("outputs/phase4_identifiability_score.csv", index=False)
    report.to_parquet("results/identifiability_scores.parquet", index=False)
    pd.DataFrame(observations).to_csv("outputs/phase4_identifiability_correlations.csv", index=False)
    return report, pd.DataFrame(observations)


def main():
    scorer = Scorer()
    for path, digest in T10_LOCK.items():
        assert sha256(path) == digest, f"T10 lock changed: {path}"
    scores = gather(scorer)
    metrics = [*METRICS, "pct_ceiling_recovered"]
    assert np.isfinite(scores[metrics].to_numpy()).all()
    selected = scores[scores.scope.eq("primary_high") | scores.locus.eq("Lrrk2")]
    selected.to_csv("outputs/phase4_ablation_ladder.csv", index=False)
    scores.to_parquet("results/ablation_ladder_summary.parquet", index=False)
    scores.to_csv(OUT / "all_locus_ablations.csv", index=False)
    anchors = scores[scores.main_ladder & scores.scope.eq("primary_high")]
    summary = anchors.groupby(["arm", "model"])[metrics].mean().reset_index()
    summary["arm"] = pd.Categorical(summary.arm, ARMS, ordered=True)
    summary = summary.sort_values(["arm", "model"])
    summary.to_csv("outputs/phase4_ablation_summary.csv", index=False)
    ident, correlations = identify(scores)
    from src.t13_paper_figures import figures

    figures(scores, summary, ident)
    times = {m: json.loads((OUT / m / "t12_audit.json").read_text()) for m in MODELS}
    for m in ("cellina_mlp", "refspatialvae"):
        times[m]["adapter"] = json.loads((OUT / f"{m}_adapter_audit.json").read_text())
    spac = Path("data/raw/spac_seq.h5ad")
    spac_audit = Path("outputs/spac_replication/completion_audit.json")
    cross_tissue = {
        "status": "source_available_replication_pending" if spac.exists() else "missing_standardized_local_dataset",
        "expected_path": spac.as_posix(),
        "covered_by_hippocampal_contract": False,
    }
    if spac_audit.is_file():
        report = json.loads(spac_audit.read_text())
        cross_tissue.update({"status": report["status"], "audit_path": spac_audit.as_posix(),
                             "full_within_tissue_ladder_complete": report["full_within_tissue_ladder_complete"]})
    save_json(OUT / "phase4_completion_audit.json", {
        "device": "cpu", "heldout_mouse": "GSM9659883", "architectures": list(MODELS),
        "T10_locked_sha256": {p.as_posix(): digest for p, digest in T10_LOCK.items()},
        "discovery_panel_mice": ["GSM8449354", "GSM9659884"],
        "scoring_expressed_genes": int(scorer.packet["expressed"].sum()),
        "r_ceil_scope": "original continuity ceiling; independent correlations are reported without ceiling normalization",
        "I_g": "within-subtype WT expression variance times RMS covariance with non-self LIANA ligands; 2x factor for supported TFs is a sensitivity",
        "T12b_scope": "Cellina MLP and RefSpatialVAE, on saved T11 backbones",
        "cross_tissue_replication": cross_tissue,
        "timings": times,
    })
    print(summary.to_string(index=False), flush=True)
    print(correlations.query("predictor == 'I_g'").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
