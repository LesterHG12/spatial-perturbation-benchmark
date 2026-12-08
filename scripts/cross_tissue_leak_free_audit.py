"""Cross-tissue (3-fold Hippocampus + 3-fold SPAC-seq) leak-free, scale-aware, and D3 convergence audit.

Uses existing saved sufficient stats / raw LFC predictions without touching any
locked historical artifacts or retraining checkpoints:
  1. Exact per-mouse zero-control reconciliation across all 6 folds (same definition
     as D7b: control_linear[targets][:, expressed] == 0.0) and per-mouse linear
     scale diagnostics for spatialprop_tempered oracle_full.
  2. Symmetric 6-fold scoring (3 Hippocampus + 3 SPAC-seq) across three contracts:
     - unmodified_lfc: log2((pred + 1e-6) / (ctrl + 1e-6))
     - shifted_log1p_vst: log2((pred + shift) / (ctrl + shift))
     - direct_additive: pred - ctrl (strictly zero shared-control denominator leak)
     alongside the zero-biology constant +0.001 dummy on every fold.
  3. 6-fold D3 convergence audit (pairwise model-model cosine, model-truth cosine,
     and 1st principal angle across core architectures: cellina_gat, cellina_mlp,
     refspatialvae) in both unmodified_lfc and direct_additive spaces.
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

import h5py
import numpy as np
import pandas as pd
from scipy import linalg
from scipy.stats import spearmanr

from src.spac_ceiling import profile as spac_profile
from src.trans_pools import PSEUDOCOUNT, systema

HIPPO_MICE = ("GSM8449354", "GSM9659883", "GSM9659884")
SPAC_MICE = ("M001", "M002", "M003")
CORE_MODELS = ("cellina_gat", "cellina_mlp", "refspatialvae")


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


def _mean_per_locus_cosine(A: np.ndarray, B: np.ndarray) -> float:
    a = np.asarray(A, dtype=np.float64)
    b = np.asarray(B, dtype=np.float64)
    coss = []
    for i in range(a.shape[0]):
        na = float(np.linalg.norm(a[i]))
        nb = float(np.linalg.norm(b[i]))
        coss.append(0.0 if (na <= 1e-12 or nb <= 1e-12) else float(np.dot(a[i], b[i]) / (na * nb)))
    return float(np.mean(coss)) if coss else float("nan")


def _first_principal_angle_deg(A: np.ndarray, B: np.ndarray) -> float:
    a = np.asarray(A, dtype=np.float64)
    b = np.asarray(B, dtype=np.float64)
    _, sa, Vta = np.linalg.svd(a, full_matrices=False)
    _, sb, Vtb = np.linalg.svd(b, full_matrices=False)
    ra = int(np.sum(sa > 1e-10 * max(float(sa[0]), 1e-15)))
    rb = int(np.sum(sb > 1e-10 * max(float(sb[0]), 1e-15)))
    if ra == 0 or rb == 0:
        return 90.0
    angles = np.degrees(linalg.subspace_angles(Vta[:ra].T, Vtb[:rb].T))
    return float(np.min(angles))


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
        if pn <= 1e-10 * tn or np.allclose(pi, pi[0], atol=1e-11):
            rhos.append(0.0)
            coss.append(0.0)
        else:
            r = spearmanr(pi, ti).statistic
            rhos.append(0.0 if not np.isfinite(r) else float(r))
            coss.append(float(np.dot(pi, ti) / (pn * tn)))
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


def _collect_d3_for_fold(
    tissue: str,
    fold: str,
    arm: str,
    scoring_mode: str,
    truth_expr: np.ndarray,
    model_mats_expr: dict[str, np.ndarray],
    d3_rows: list[dict],
) -> None:
    avail = [m for m in CORE_MODELS if m in model_mats_expr]
    if len(avail) < 2:
        return
    mm_coss, mm_angs = [], []
    for i in range(len(avail)):
        for j in range(i + 1, len(avail)):
            ma, mb = avail[i], avail[j]
            mm_coss.append(_mean_per_locus_cosine(model_mats_expr[ma], model_mats_expr[mb]))
            mm_angs.append(_first_principal_angle_deg(model_mats_expr[ma], model_mats_expr[mb]))
    mt_coss = [_mean_per_locus_cosine(model_mats_expr[m], truth_expr) for m in avail]
    cos_gat_vae = (
        _mean_per_locus_cosine(model_mats_expr["cellina_gat"], model_mats_expr["refspatialvae"])
        if ("cellina_gat" in model_mats_expr and "refspatialvae" in model_mats_expr)
        else float("nan")
    )
    ang_gat_vae = (
        _first_principal_angle_deg(model_mats_expr["cellina_gat"], model_mats_expr["refspatialvae"])
        if ("cellina_gat" in model_mats_expr and "refspatialvae" in model_mats_expr)
        else float("nan")
    )
    d3_rows.append(
        {
            "tissue": tissue,
            "fold": fold,
            "arm": arm,
            "scoring_mode": scoring_mode,
            "mean_model_model_cosine": float(np.mean(mm_coss)),
            "mean_model_truth_cosine": float(np.mean(mt_coss)),
            "model_minus_truth_cosine": float(np.mean(mm_coss) - np.mean(mt_coss)),
            "mean_first_principal_angle_deg": float(np.mean(mm_angs)),
            "gat_vae_cosine": cos_gat_vae,
            "gat_vae_first_angle_deg": ang_gat_vae,
        }
    )


def _compare_pair_matrices(mat_a: np.ndarray, mat_b: np.ndarray, shared_expr: np.ndarray) -> dict[str, float]:
    a = np.asarray(mat_a, dtype=np.float64)[:, shared_expr]
    b = np.asarray(mat_b, dtype=np.float64)[:, shared_expr]
    all_rhos, coss, top200_rhos = [], [], []
    for i in range(a.shape[0]):
        ai, bi = a[i], b[i]
        na = float(np.linalg.norm(ai))
        nb = float(np.linalg.norm(bi))
        if na <= 1e-12 or nb <= 1e-12:
            continue
        r_all = spearmanr(ai, bi).statistic
        all_rhos.append(0.0 if not np.isfinite(r_all) else float(r_all))
        coss.append(float(np.dot(ai, bi) / (na * nb)))
        k_top = min(200, ai.shape[0])
        top_idx = np.argsort(-np.abs(ai))[:k_top]
        r_top = spearmanr(ai[top_idx], bi[top_idx]).statistic
        top200_rhos.append(0.0 if not np.isfinite(r_top) else float(r_top))
    return {
        "n_shared_targets": int(a.shape[0]),
        "n_shared_expressed": int(shared_expr.sum()),
        "all_gene_spearman_median": float(np.median(all_rhos)) if all_rhos else float("nan"),
        "top200_abs_a_spearman_median": float(np.median(top200_rhos)) if top200_rhos else float("nan"),
        "mean_cosine": float(np.mean(coss)) if coss else float("nan"),
        "first_principal_angle_deg": _first_principal_angle_deg(a, b) if (a.shape[0] > 0 and shared_expr.sum() > 0) else float("nan"),
    }


def _collect_repro_rows(
    tissue: str,
    truth_by_mouse: dict[str, dict[str, np.ndarray]],
    repro_rows: list[dict],
) -> None:
    mice = sorted(truth_by_mouse.keys())
    for i in range(len(mice)):
        for j in range(i + 1, len(mice)):
            ma, mb = mice[i], mice[j]
            shared_expr = truth_by_mouse[ma]["expressed"] & truth_by_mouse[mb]["expressed"]
            for mode in ("direct_additive", "shifted_log1p_vst", "unmodified_lfc"):
                stats = _compare_pair_matrices(truth_by_mouse[ma][mode], truth_by_mouse[mb][mode], shared_expr)
                repro_rows.append(
                    {
                        "tissue": tissue,
                        "mouse_a": ma,
                        "mouse_b": mb,
                        "scoring_mode": mode,
                        **stats,
                    }
                )


def audit_hippo_3fold(out_rows: list[dict], zero_rows: list[dict], d3_rows: list[dict], repro_rows: list[dict]) -> dict[str, float]:
    pkt = np.load(REPO_ROOT / "outputs/limits_study/hippo_scoring_packet_3fold.npz", allow_pickle=True)
    loci_all = pkt["loci"].astype(str)
    ntc_idx = int(np.flatnonzero(loci_all == "safe_harbour_ntc")[0])
    targets = np.flatnonzero(loci_all != "safe_harbour_ntc")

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

    ctrl_zero_fracs = []
    truth_by_mouse: dict[str, dict[str, np.ndarray]] = {}
    for mouse in HIPPO_MICE:
        expressed = pkt[f"{mouse}/expressed"].astype(bool)
        raw_truth_full = pkt[f"{mouse}/All/raw_truth"].astype(np.float64)
        truth_unmod = systema(raw_truth_full, targets, ntc_idx)[targets]

        ref_npz = np.load(
            REPO_ROOT / f"outputs/limits_study/hippo/{mouse}/cellina_gat/pooled_sufficient_stats.npz",
            allow_pickle=True,
        )
        w = ref_npz["weight_sums"][0][:, None].astype(np.float64)
        ctrl_lin_full = ref_npz["control_weighted_sum"][0].astype(np.float64) / np.maximum(w, 1e-12)
        zero_expr = float((ctrl_lin_full[targets][:, expressed] == 0.0).mean())
        zero_all = float((ctrl_lin_full[targets] == 0.0).mean())
        ctrl_zero_fracs.append(zero_expr)

        pert_lin_full = np.maximum((ctrl_lin_full + PSEUDOCOUNT) * np.power(2.0, raw_truth_full) - PSEUDOCOUNT, 0.0)
        pos_ctrl = ctrl_lin_full[targets][:, expressed][ctrl_lin_full[targets][:, expressed] > 0.0]
        vst_shift = float(np.median(pos_ctrl)) if pos_ctrl.size > 0 else 1.0

        truth_add = systema(pert_lin_full - ctrl_lin_full, targets, ntc_idx)[targets]
        truth_vst = systema(_shifted_log1p_vst(pert_lin_full, ctrl_lin_full, vst_shift), targets, ntc_idx)[targets]
        truth_by_mouse[mouse] = {
            "expressed": expressed,
            "unmodified_lfc": truth_unmod,
            "direct_additive": truth_add,
            "shifted_log1p_vst": truth_vst,
        }

        dummy_lin_full = ctrl_lin_full + 1e-3
        dummy_raw_full = np.log2((dummy_lin_full + PSEUDOCOUNT) / (ctrl_lin_full + PSEUDOCOUNT))
        for mode_name, p_mat, t_mat in (
            ("unmodified_lfc", systema(dummy_raw_full, targets, ntc_idx)[targets], truth_unmod),
            ("direct_additive", systema(dummy_lin_full - ctrl_lin_full, targets, ntc_idx)[targets], truth_add),
            ("shifted_log1p_vst", systema(_shifted_log1p_vst(dummy_lin_full, ctrl_lin_full, vst_shift), targets, ntc_idx)[targets], truth_vst),
        ):
            out_rows.append(
                {
                    "tissue": "hippo",
                    "fold": mouse,
                    "model": "dummy_const_plus_0.001",
                    "arm": "zero_biology",
                    "scoring_mode": mode_name,
                    **_score_matrix(p_mat, t_mat, expressed),
                }
            )

        d3_store: dict[tuple[str, str], dict[str, np.ndarray]] = {}
        npz_cache: dict[str, np.lib.npyio.NpzFile] = {"cellina_gat": ref_npz}
        sp_diag = {"sp_tempered_oracle_max_abs_delta": float("nan"), "sp_tempered_oracle_r2": float("nan")}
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

            p_unmod = systema(raw_pred, targets, ntc_idx)[targets]
            p_add = systema(pf - cf, targets, ntc_idx)[targets]
            p_vst = systema(_shifted_log1p_vst(pf, cf, vst_shift), targets, ntc_idx)[targets]
            for mode_name, p_mat, t_mat in (
                ("unmodified_lfc", p_unmod, truth_unmod),
                ("direct_additive", p_add, truth_add),
                ("shifted_log1p_vst", p_vst, truth_vst),
            ):
                m_res = _score_matrix(p_mat, t_mat, expressed)
                out_rows.append(
                    {
                        "tissue": "hippo",
                        "fold": mouse,
                        "model": model_name,
                        "arm": arm,
                        "scoring_mode": mode_name,
                        **m_res,
                    }
                )
                if model_name in CORE_MODELS and mode_name in ("unmodified_lfc", "direct_additive"):
                    d3_store.setdefault((arm, mode_name), {})[model_name] = p_mat[:, expressed]
                if model_name == "spatialprop_tempered" and arm == "oracle_full" and mode_name == "direct_additive":
                    sp_diag["sp_tempered_oracle_max_abs_delta"] = float(np.abs((pf - cf)[targets][:, expressed]).max())
                    sp_diag["sp_tempered_oracle_r2"] = m_res["median_r2"]

        for arm in ("hard_zero", "oracle_full"):
            _collect_d3_for_fold("hippo", mouse, arm, "unmodified_lfc", truth_unmod[:, expressed], d3_store.get((arm, "unmodified_lfc"), {}), d3_rows)
            _collect_d3_for_fold("hippo", mouse, arm, "direct_additive", truth_add[:, expressed], d3_store.get((arm, "direct_additive"), {}), d3_rows)

        zero_rows.append(
            {
                "tissue": "hippo",
                "fold": mouse,
                "n_targets": int(len(targets)),
                "n_expressed_genes": int(expressed.sum()),
                "zero_ctrl_frac_expressed": zero_expr,
                "zero_ctrl_frac_all_genes": zero_all,
                **sp_diag,
            }
        )

    _collect_repro_rows("hippo", truth_by_mouse, repro_rows)
    return {"hippo_ctrl_zero_frac_mean": float(np.mean(ctrl_zero_fracs))}


def audit_spac_3fold(out_rows: list[dict], zero_rows: list[dict], d3_rows: list[dict], repro_rows: list[dict]) -> dict[str, float]:
    sc = np.load(REPO_ROOT / "outputs/spac_replication/gpu_indomain/scoring_contract.npz", allow_pickle=True)
    frame = np.load(REPO_ROOT / "outputs/spac_replication/gpu_indomain/cohort_manifest.npz", allow_pickle=True)
    cols = frame["gene_indices"]
    animals = [str(a) for a in sc["animals"]]
    targets = sc["targets"].astype(int)
    ntc_idx = int(sc["ntc"])

    with h5py.File(REPO_ROOT / "outputs/spac_replication/cpu_followup/multiring_moments.h5", "r") as src:
        cache = src["knn_15"]
        moments = np.stack([cache[m]["moments"][:][..., cols] for m in animals])
        weights = np.stack([cache[m]["weight"][:] for m in animals])
        squared = np.stack([cache[m]["weight_squared"][:] for m in animals])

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

    ctrl_zero_fracs = []
    truth_by_mouse: dict[str, dict[str, np.ndarray]] = {}
    for idx, mouse in enumerate(SPAC_MICE):
        a_idx = animals.index(mouse)
        expressed = sc["expressed"][a_idx].astype(bool)

        w_i = weights[a_idx][:, None].astype(np.float64)
        case_lin_full, ctrl_lin_full = (moments[a_idx, :2] / np.maximum(w_i, 1e-12)).astype(np.float64)
        raw_truth_full = spac_profile(moments, weights, squared, [a_idx])
        truth_unmod = systema(raw_truth_full, targets, ntc_idx)[targets]
        np.testing.assert_allclose(truth_unmod, sc["truth"][a_idx][targets], atol=1e-10)

        zero_expr = float((ctrl_lin_full[targets][:, expressed] == 0.0).mean())
        zero_all = float((ctrl_lin_full[targets] == 0.0).mean())
        ctrl_zero_fracs.append(zero_expr)

        pos_ctrl = ctrl_lin_full[targets][:, expressed][ctrl_lin_full[targets][:, expressed] > 0.0]
        vst_shift = float(np.median(pos_ctrl)) if pos_ctrl.size > 0 else 1.0

        truth_add = systema(case_lin_full - ctrl_lin_full, targets, ntc_idx)[targets]
        truth_vst = systema(_shifted_log1p_vst(case_lin_full, ctrl_lin_full, vst_shift), targets, ntc_idx)[targets]
        truth_by_mouse[mouse] = {
            "expressed": expressed,
            "unmodified_lfc": truth_unmod,
            "direct_additive": truth_add,
            "shifted_log1p_vst": truth_vst,
        }

        # Zero-biology constant +0.001 dummy
        dummy_lin_full = ctrl_lin_full + 1e-3
        dummy_raw_full = np.log2((dummy_lin_full + PSEUDOCOUNT) / (ctrl_lin_full + PSEUDOCOUNT))
        for mode_name, p_mat, t_mat in (
            ("unmodified_lfc", systema(dummy_raw_full, targets, ntc_idx)[targets], truth_unmod),
            ("direct_additive", systema(dummy_lin_full - ctrl_lin_full, targets, ntc_idx)[targets], truth_add),
            ("shifted_log1p_vst", systema(_shifted_log1p_vst(dummy_lin_full, ctrl_lin_full, vst_shift), targets, ntc_idx)[targets], truth_vst),
        ):
            out_rows.append(
                {
                    "tissue": "spac",
                    "fold": mouse,
                    "model": "dummy_const_plus_0.001",
                    "arm": "zero_biology",
                    "scoring_mode": mode_name,
                    **_score_matrix(p_mat, t_mat, expressed),
                }
            )

        d3_store: dict[tuple[str, str], dict[str, np.ndarray]] = {}
        for folder, model_name, arm in spac_specs:
            path = REPO_ROOT / f"outputs/limits_study/spac/{mouse}/{folder}/pooled_raw_lfc.npz"
            if not path.exists():
                continue
            z = np.load(path, allow_pickle=True)
            if arm not in z.files:
                continue
            raw_pred = z[arm].astype(np.float64)
            # Invert raw_pred = log2((pred_lin + 1e-6) / (ctrl_lin + 1e-6)) to linear prediction
            pred_lin = np.maximum((ctrl_lin_full + PSEUDOCOUNT) * np.power(2.0, raw_pred) - PSEUDOCOUNT, 0.0)

            p_unmod = systema(raw_pred, targets, ntc_idx)[targets]
            p_add = systema(pred_lin - ctrl_lin_full, targets, ntc_idx)[targets]
            p_vst = systema(_shifted_log1p_vst(pred_lin, ctrl_lin_full, vst_shift), targets, ntc_idx)[targets]
            for mode_name, p_mat, t_mat in (
                ("unmodified_lfc", p_unmod, truth_unmod),
                ("direct_additive", p_add, truth_add),
                ("shifted_log1p_vst", p_vst, truth_vst),
            ):
                out_rows.append(
                    {
                        "tissue": "spac",
                        "fold": mouse,
                        "model": model_name,
                        "arm": arm,
                        "scoring_mode": mode_name,
                        **_score_matrix(p_mat, t_mat, expressed),
                    }
                )
                if model_name in CORE_MODELS and mode_name in ("unmodified_lfc", "direct_additive"):
                    d3_store.setdefault((arm, mode_name), {})[model_name] = p_mat[:, expressed]

        for arm in ("hard_zero", "oracle_full"):
            _collect_d3_for_fold("spac", mouse, arm, "unmodified_lfc", truth_unmod[:, expressed], d3_store.get((arm, "unmodified_lfc"), {}), d3_rows)
            _collect_d3_for_fold("spac", mouse, arm, "direct_additive", truth_add[:, expressed], d3_store.get((arm, "direct_additive"), {}), d3_rows)

        zero_rows.append(
            {
                "tissue": "spac",
                "fold": mouse,
                "n_targets": int(len(targets)),
                "n_expressed_genes": int(expressed.sum()),
                "zero_ctrl_frac_expressed": zero_expr,
                "zero_ctrl_frac_all_genes": zero_all,
                "sp_tempered_oracle_max_abs_delta": float("nan"),
                "sp_tempered_oracle_r2": float("nan"),
            }
        )

    _collect_repro_rows("spac", truth_by_mouse, repro_rows)
    return {
        "spac_ctrl_zero_frac_mean": float(np.mean(ctrl_zero_fracs)),
        "spac_near_far_distance_status": "non_estimable (0/9 folds with eligible near/far centers)",
    }


def main() -> None:
    rows: list[dict] = []
    zero_rows: list[dict] = []
    d3_rows: list[dict] = []
    repro_rows: list[dict] = []
    meta: dict = {}
    meta.update(audit_hippo_3fold(rows, zero_rows, d3_rows, repro_rows))
    meta.update(audit_spac_3fold(rows, zero_rows, d3_rows, repro_rows))

    out_dir = REPO_ROOT / "outputs/limits_study/d1_d8"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)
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

    zero_df = pd.DataFrame(zero_rows)
    zero_df.to_csv(out_dir / "per_mouse_zero_control_audit.csv", index=False)

    d3_df = pd.DataFrame(d3_rows)
    d3_df.to_csv(out_dir / "cross_tissue_d3_6fold.csv", index=False)
    d3_agg = (
        d3_df.groupby(["tissue", "arm", "scoring_mode"], as_index=False)[
            [
                "mean_model_model_cosine",
                "mean_model_truth_cosine",
                "model_minus_truth_cosine",
                "mean_first_principal_angle_deg",
                "gat_vae_cosine",
                "gat_vae_first_angle_deg",
            ]
        ]
        .mean()
    )
    d3_agg.to_csv(out_dir / "cross_tissue_d3_summary.csv", index=False)

    repro_df = pd.DataFrame(repro_rows)
    repro_df.to_csv(out_dir / "mouse_to_mouse_reproducibility.csv", index=False)
    repro_agg = (
        repro_df.groupby(["tissue", "scoring_mode"], as_index=False)[
            ["n_shared_targets", "n_shared_expressed", "all_gene_spearman_median", "top200_abs_a_spearman_median", "mean_cosine", "first_principal_angle_deg"]
        ]
        .mean()
    )
    repro_agg.to_csv(out_dir / "mouse_to_mouse_reproducibility_summary.csv", index=False)

    (out_dir / "cross_tissue_leak_free_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("=== Zero-Control & SpatialProp Scale Reconciliation ===")
    print(zero_df.to_string(index=False))
    print("\n=== Direct Mouse-to-Mouse Biological Reproducibility ===")
    print(repro_df.to_string(index=False))
    print("\n=== Mouse-to-Mouse Mean Across 3 Pairs ===")
    print(repro_agg.to_string(index=False))
    print("\n=== 6-Fold D3 Convergence Summary ===")
    print(d3_agg.to_string(index=False))
    print("\n=== Cross-Tissue Mean Across 3 Folds (direct_additive & unmodified_lfc) ===")
    print(agg[agg["scoring_mode"].isin(["direct_additive", "unmodified_lfc"])].to_string(index=False))


if __name__ == "__main__":
    main()
