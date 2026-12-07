"""Cross-tissue (3-fold Hippocampus + 3-fold SPAC-seq) leak-free & scale-aware audit.

Uses existing saved sufficient stats / raw LFC predictions without touching any
locked historical artifacts or retraining checkpoints:
  1. All 3 Hippocampus LOMO folds (GSM8449354, GSM9659883, GSM9659884):
     - Exact linear control & prediction means from pooled_sufficient_stats.npz
     - Exact linear truth inverted from uncentered raw_truth in hippo_scoring_packet_3fold.npz
     - Unmodified 1e-6 LFC, zero-leak direct additive delta, and pseudocount-free
       shifted_log1p VST metrics (Spearman rho, cosine, amplitude ratio, R^2, PR)
     - Zero-biology constant +0.001 dummy leak check per fold
  2. All 3 SPAC-seq LOMO folds (M001, M002, M003):
     - Scale-aware D2 metrics (amplitude ratio, relative error, R^2, PR) & Spearman rho
       against the locked scoring contract
     - Zero-biology constant +0.001 dummy leak check against SPAC control_mean == 0 entries
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(".cache/numba").resolve()))

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.trans_pools import PSEUDOCOUNT, systema

HIPPO_MICE = ("GSM8449354", "GSM9659883", "GSM9659884")
SPAC_MICE = ("M001", "M002", "M003")


def _effective_dim_pr(mat: np.ndarray) -> float:
    x = np.asarray(mat, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    if np.allclose(x, 0.0):
        return 0.0
    s = np.linalg.svd(x, full_matrices=False, compute_uv=False)
    s2 = s ** 2
    denom = float(np.sum(s2 ** 2))
    if denom <= 0.0:
        return 0.0
    return float((np.sum(s2) ** 2) / denom)


def _score_matrix(pred: np.ndarray, truth: np.ndarray, expressed: np.ndarray) -> dict[str, float]:
    p = np.asarray(pred, dtype=np.float64)[:, expressed]
    t = np.asarray(truth, dtype=np.float64)[:, expressed]
    rhos, coss, amps, rels, r2s = [], [], [], [], []
    for i in range(p.shape[0]):
        pi, ti = p[i], t[i]
        tn = float(np.linalg.norm(ti))
        pn = float(np.linalg.norm(pi))
        if tn <= 1e-12:
            continue
        r = spearmanr(pi, ti).statistic
        rhos.append(0.0 if not np.isfinite(r) else float(r))
        coss.append(0.0 if pn <= 1e-12 else float(np.dot(pi, ti) / (pn * tn)))
        amps.append(pn / tn)
        err = float(np.linalg.norm(pi - ti))
        rels.append(err / tn)
        r2s.append(1.0 - (err ** 2) / (tn ** 2))
    return {
        "all_gene_spearman_median": float(np.median(rhos)) if rhos else float("nan"),
        "mean_cosine": float(np.mean(coss)) if coss else float("nan"),
        "median_amp_ratio": float(np.median(amps)) if amps else float("nan"),
        "median_rel_error": float(np.median(rels)) if rels else float("nan"),
        "median_r2": float(np.median(r2s)) if r2s else float("nan"),
        "effective_dim_pr": _effective_dim_pr(p),
    }


def _shifted_log1p_vst(x_lin: np.ndarray, ctrl_lin: np.ndarray, shift: float) -> np.ndarray:
    return np.log2((np.maximum(x_lin, 0.0) + shift) / (np.maximum(ctrl_lin, 0.0) + shift))


def audit_hippo_3fold(out_rows: list[dict]) -> dict[str, float]:
    pkt = np.load(REPO_ROOT / "outputs/limits_study/hippo_scoring_packet_3fold.npz", allow_pickle=True)
    loci_all = pkt["loci"].astype(str)
    ntc_idx = int(np.flatnonzero(loci_all == "safe_harbour_ntc")[0])
    targets = np.flatnonzero(loci_all != "safe_harbour_ntc")
    ctrl_zero_fracs = []

    model_specs = [
        ("cellina_gat", "cellina_gat", "pred__cellina_gat__hard_zero", "hard_zero"),
        ("cellina_gat", "cellina_gat", "pred__cellina_gat__oracle_full", "oracle_full"),
        ("cellina_mlp", "cellina_mlp", "pred__cellina_mlp__hard_zero", "hard_zero"),
        ("cellina_mlp", "cellina_mlp", "pred__cellina_mlp__oracle_full", "oracle_full"),
        ("refspatialvae", "refspatialvae", "pred__refspatialvae__hard_zero", "hard_zero"),
        ("refspatialvae", "refspatialvae", "pred__refspatialvae__oracle_full", "oracle_full"),
        ("spatialprop", "spatialprop_raw", "pred__spatialprop_raw__hard_zero", "hard_zero"),
        ("spatialprop", "spatialprop_raw", "pred__spatialprop_raw__oracle_full", "oracle_full"),
        ("spatialprop", "spatialprop_tempered", "pred__spatialprop_tempered__hard_zero", "hard_zero"),
        ("spatialprop", "spatialprop_tempered", "pred__spatialprop_tempered__oracle_full", "oracle_full"),
        ("concert_probes", "concert", "pred__concert__correct_guide", "correct_guide"),
    ]

    for mouse in HIPPO_MICE:
        expressed = pkt[f"{mouse}/expressed"].astype(bool)
        raw_truth_full = pkt[f"{mouse}/All/raw_truth"].astype(np.float64)
        truth_unmod = systema(raw_truth_full, targets, ntc_idx)[targets]

        # Load reference linear control from cellina_gat sufficient stats (identical across models)
        ref_npz = np.load(
            REPO_ROOT / f"outputs/limits_study/hippo/{mouse}/cellina_gat/pooled_sufficient_stats.npz",
            allow_pickle=True,
        )
        w = ref_npz["weight_sums"][0][:, None].astype(np.float64)
        ctrl_lin_full = ref_npz["control_weighted_sum"][0].astype(np.float64) / np.maximum(w, 1e-12)
        ctrl_zero_fracs.append(float((ctrl_lin_full[targets][:, expressed] == 0.0).mean()))

        # Recover exact linear truth from raw_truth = log2((pert_lin + 1e-6)/(ctrl_lin + 1e-6))
        pert_lin_full = np.maximum((ctrl_lin_full + PSEUDOCOUNT) * np.power(2.0, raw_truth_full) - PSEUDOCOUNT, 0.0)
        pos_ctrl = ctrl_lin_full[targets][:, expressed][ctrl_lin_full[targets][:, expressed] > 0.0]
        vst_shift = float(np.median(pos_ctrl)) if pos_ctrl.size > 0 else 1.0

        truth_add = systema(pert_lin_full - ctrl_lin_full, targets, ntc_idx)[targets]
        truth_vst = systema(_shifted_log1p_vst(pert_lin_full, ctrl_lin_full, vst_shift), targets, ntc_idx)[targets]

        # Zero-biology constant +0.001 dummy
        dummy_lin_full = ctrl_lin_full + 1e-3
        dummy_raw_full = np.log2((dummy_lin_full + PSEUDOCOUNT) / (ctrl_lin_full + PSEUDOCOUNT))
        for mode_name, p_mat, t_mat in (
            ("unmodified_lfc", systema(dummy_raw_full, targets, ntc_idx)[targets], truth_unmod),
            ("direct_additive", systema(dummy_lin_full - ctrl_lin_full, targets, ntc_idx)[targets], truth_add),
            ("shifted_log1p_vst", systema(_shifted_log1p_vst(dummy_lin_full, ctrl_lin_full, vst_shift), targets, ntc_idx)[targets], truth_vst),
        ):
            m = _score_matrix(p_mat, t_mat, expressed)
            out_rows.append(
                {
                    "tissue": "hippo",
                    "fold": mouse,
                    "model": "dummy_const_plus_0.001",
                    "arm": "zero_biology",
                    "scoring_mode": mode_name,
                    **m,
                }
            )

        npz_cache: dict[str, np.lib.npyio.NpzFile] = {"cellina_gat": ref_npz}
        for folder, model_name, key, arm in model_specs:
            path = REPO_ROOT / f"outputs/limits_study/hippo/{mouse}/{folder}/pooled_sufficient_stats.npz"
            if not path.exists():
                continue
            if folder not in npz_cache:
                npz_cache[folder] = np.load(path, allow_pickle=True)
            z = npz_cache[folder]
            if key not in z.files:
                continue
            wf = z["weight_sums"][0][:, None].astype(np.float64)
            cf = z["control_weighted_sum"][0].astype(np.float64) / np.maximum(wf, 1e-12)
            pf = z[key][0].astype(np.float64) / np.maximum(wf, 1e-12)
            raw_pred = np.log2((np.maximum(pf, 0.0) + PSEUDOCOUNT) / (np.maximum(cf, 0.0) + PSEUDOCOUNT))
            for mode_name, p_mat, t_mat in (
                ("unmodified_lfc", systema(raw_pred, targets, ntc_idx)[targets], truth_unmod),
                ("direct_additive", systema(pf - cf, targets, ntc_idx)[targets], truth_add),
                ("shifted_log1p_vst", systema(_shifted_log1p_vst(pf, cf, vst_shift), targets, ntc_idx)[targets], truth_vst),
            ):
                m = _score_matrix(p_mat, t_mat, expressed)
                out_rows.append(
                    {
                        "tissue": "hippo",
                        "fold": mouse,
                        "model": model_name,
                        "arm": arm,
                        "scoring_mode": mode_name,
                        **m,
                    }
                )

    return {"hippo_ctrl_zero_frac_mean": float(np.mean(ctrl_zero_fracs))}


def audit_spac_3fold(out_rows: list[dict]) -> dict[str, float]:
    sc = np.load(REPO_ROOT / "outputs/spac_replication/gpu_indomain/scoring_contract.npz", allow_pickle=True)
    animals = [str(a) for a in sc["animals"]]
    targets = sc["targets"].astype(int)
    ntc_idx = int(sc["ntc"])
    ctrl_zero_fracs = []

    spac_specs = [
        ("cellina_gat", "cellina_gat", "hard_zero"),
        ("cellina_gat", "cellina_gat", "oracle_full"),
        ("cellina_mlp", "cellina_mlp", "hard_zero"),
        ("cellina_mlp", "cellina_mlp", "oracle_full"),
        ("refspatialvae", "refspatialvae", "hard_zero"),
        ("refspatialvae", "refspatialvae", "oracle_full"),
        ("linear_cis_shift", "linear_cis_shift", "hard_zero"),
        ("concert_probes", "concert", "correct_guide"),
    ]

    for idx, mouse in enumerate(SPAC_MICE):
        a_idx = animals.index(mouse)
        expressed = sc["expressed"][a_idx].astype(bool)
        truth_sys = sc["truth"][a_idx][targets].astype(np.float64)
        ctrl_lin = sc["control_mean"][a_idx].astype(np.float64)
        ctrl_zero_fracs.append(float((ctrl_lin[targets][:, expressed] == 0.0).mean()))

        # Zero-biology constant +0.001 dummy on SPAC unmodified 1e-6 LFC
        dummy_raw = np.log2((ctrl_lin + 1e-3 + PSEUDOCOUNT) / (ctrl_lin + PSEUDOCOUNT))
        m_dummy = _score_matrix(systema(dummy_raw, targets, ntc_idx)[targets], truth_sys, expressed)
        out_rows.append(
            {
                "tissue": "spac",
                "fold": mouse,
                "model": "dummy_const_plus_0.001",
                "arm": "zero_biology",
                "scoring_mode": "unmodified_lfc",
                **m_dummy,
            }
        )

        for folder, model_name, arm in spac_specs:
            path = REPO_ROOT / f"outputs/limits_study/spac/{mouse}/{folder}/pooled_raw_lfc.npz"
            if not path.exists():
                continue
            z = np.load(path, allow_pickle=True)
            if arm not in z.files:
                continue
            pred_sys = systema(z[arm].astype(np.float64), targets, ntc_idx)[targets]
            m = _score_matrix(pred_sys, truth_sys, expressed)
            out_rows.append(
                {
                    "tissue": "spac",
                    "fold": mouse,
                    "model": model_name,
                    "arm": arm,
                    "scoring_mode": "unmodified_lfc",
                    **m,
                }
            )

    return {"spac_ctrl_zero_frac_mean": float(np.mean(ctrl_zero_fracs))}


def main() -> None:
    rows: list[dict] = []
    meta = {}
    meta.update(audit_hippo_3fold(rows))
    meta.update(audit_spac_3fold(rows))

    df = pd.DataFrame(rows)
    out_dir = REPO_ROOT / "outputs/limits_study/d1_d8"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "cross_tissue_leak_free_per_fold.csv", index=False)

    agg = (
        df.groupby(["tissue", "model", "arm", "scoring_mode"], as_index=False)[
            [
                "all_gene_spearman_median",
                "mean_cosine",
                "median_amp_ratio",
                "median_rel_error",
                "median_r2",
                "effective_dim_pr",
            ]
        ]
        .mean()
        .sort_values(["tissue", "scoring_mode", "arm", "model"])
    )
    agg.to_csv(out_dir / "cross_tissue_leak_free_summary.csv", index=False)
    (out_dir / "cross_tissue_leak_free_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print("\n=== Cross-Tissue Mean Across 3 Folds ===")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
