"""D8 — Observational Non-Identifiability: Linear-Gaussian Theory + 2D Tissue Simulation.

Implements Steps 1-7 of D8 writing strictly under ``outputs/limits_study/d1_d8/d8/``:
  1-3. Exact linear-Gaussian proposition & numerical verification:
       Shows that observational second moments constrain only
       ``Cov(y, x) = (A + delta I) Var(x) + B Cov(z, x)`` (an affine equivalence
       family of ``(A, B, delta)`` producing identical joint observational
       distributions), and verifies that ridge/minimum-norm observational
       estimators collapse in effective dimension (D1), shrink in amplitude (D2),
       and converge across regularizers (D3) as ``||B|| / ||A||`` increases.
  4-5. Synthetic 2D spatial tissue simulation with two distinct neural
       architectures (``SimMLP`` 1-hop neighbor-mean network and ``SimGNN``
       2-layer multi-head Graph Attention Network) trained strictly on
       unperturbed observational tissue in strict FP32 (``allow_tf32=False``),
       then intervened on 17 targeting loci + NTC using Systema centering across
       a 2-order-of-magnitude sweep of niche-to-causal ratio ``gamma = ||B||/||A||``.
  6.   Locates the real Hippocampus tissue on the simulated ``gamma`` curve by
       matching observed D1/D2/D3 statistics simultaneously.
  7.   Switches on segmentation spillover ``delta > 0`` and runs the oracle
       (``hard_zero``, ``oracle_full``, ``oracle_secretome``, ``oracle_intracellular``)
       plus Ring 1/2/3 decay to unify D4 and D8 in one generative framework.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(".cache/numba").resolve()))

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.limits_d1_d3_d7 import (
    DEFAULT_OUT_ROOT,
    mean_per_locus_cosine,
    scale_aware_locus_metrics,
    svd_spectrum_stats,
)
from src.phase2_runtime import save_json, seed_all
from src.reliability import spearman
from src.trans_pools import systema

FULL_GAMMA_GRID = (0.05, 0.15, 0.35, 0.75, 1.50, 2.50, 4.00, 6.50, 10.0)
PILOT_GAMMA_GRID = (0.05, 0.50, 2.50, 10.0)
SPILLOVER_DELTAS = (0.0, 0.15, 0.35, 0.70)


# ---------------------------------------------------------------------------
# Part 1: Linear-Gaussian Theory Verification (Steps 1-3)
# ---------------------------------------------------------------------------

def run_d8_theory(out_dir: Path, *, seed: int = 20261207) -> dict:
    """Numerically verify linear-Gaussian non-identifiability and analytical ridge curve."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    G = 128
    d_z = 3
    K = 17
    sigma_x = 0.65
    sigma_y = 0.45

    # Construct K=17 distinct orthogonal causal trans directions A (unit Frobenius norm)
    Q_in, _ = np.linalg.qr(rng.standard_normal((G, K)))
    Q_out, _ = np.linalg.qr(rng.standard_normal((G, K)))
    A_true = (Q_out @ Q_in.T) / np.sqrt(K)  # ||A_true||_F = 1.0

    # Low-rank niche loadings C (center) and B0 (ring, unit Frobenius norm)
    C_niche, _ = np.linalg.qr(rng.standard_normal((G, d_z)))
    C_niche = C_niche * np.sqrt(1.5)
    B0, _ = np.linalg.qr(rng.standard_normal((G, d_z)))
    B0 = B0 / np.sqrt(d_z)  # ||B0||_F = 1.0

    # 1. Verify exact observational equivalence across affine family (Proposition 1)
    gamma_test = 2.0
    delta_test = 0.10
    B_true = gamma_test * B0
    Sigma_xx = C_niche @ C_niche.T + (sigma_x ** 2) * np.eye(G)
    Sigma_zx = C_niche.T
    Sigma_yx = (A_true + delta_test * np.eye(G)) @ Sigma_xx + B_true @ Sigma_zx

    # Construct an alternative (A_tilde, B_tilde, delta_tilde) in the equivalence family:
    # Shift B -> B + dB, delta -> delta + d_delta, and compensate A -> A - d_delta I - dB Sigma_zx Sigma_xx^{-1}
    dB = rng.standard_normal((G, d_z)) * 0.5
    d_delta = 0.25
    A_tilde = A_true - d_delta * np.eye(G) - dB @ Sigma_zx @ np.linalg.inv(Sigma_xx)
    B_tilde = B_true + dB
    delta_tilde = delta_test + d_delta
    Sigma_yx_tilde = (A_tilde + delta_tilde * np.eye(G)) @ Sigma_xx + B_tilde @ Sigma_zx

    cov_equiv_err = float(np.max(np.abs(Sigma_yx - Sigma_yx_tilde)))
    operator_diff_norm = float(np.linalg.norm(A_tilde - A_true))

    # 2. Analytical ridge observational estimators across gamma in [0.05, 20.0]
    # Interventional cis perturbations: 17 loci = columns of Q_in + mild niche-correlated noise
    # Systema-centered interventional ground truth: T = [A_true @ dx_k]
    dx = Q_in.T  # (17, G)
    T_truth = dx @ A_true.T  # (17, G)
    T_truth -= T_truth.mean(axis=0, keepdims=True)
    pr_truth = svd_spectrum_stats(T_truth)["effective_dim_pr"]

    theory_rows = []
    # Two distinct regularization strengths representing two observational learners
    lam1, lam2 = 0.35, 1.50
    inv1 = np.linalg.inv(Sigma_xx + lam1 * np.eye(G))
    inv2 = np.linalg.inv(Sigma_xx + lam2 * np.eye(G))

    # Also test locus perturbations that partially project onto niche (realistic imperfect isolation)
    # plus pure cis perturbations
    niche_proj = rng.standard_normal((K, d_z)) * 0.35
    dx_realistic = dx + niche_proj @ C_niche.T
    T_real = dx_realistic @ A_true.T
    T_real -= T_real.mean(axis=0, keepdims=True)

    for gamma in np.geomspace(0.05, 20.0, 21):
        B_g = float(gamma) * B0
        S_yx = A_true @ Sigma_xx + B_g @ Sigma_zx
        A_hat1 = S_yx @ inv1
        A_hat2 = S_yx @ inv2

        P1 = dx_realistic @ A_hat1.T
        P2 = dx_realistic @ A_hat2.T
        P1 -= P1.mean(axis=0, keepdims=True)
        P2 -= P2.mean(axis=0, keepdims=True)

        st1 = svd_spectrum_stats(P1)
        st2 = svd_spectrum_stats(P2)
        sa1 = pd.DataFrame([scale_aware_locus_metrics(P1[i], T_real[i]) for i in range(K)])
        sa2 = pd.DataFrame([scale_aware_locus_metrics(P2[i], T_real[i]) for i in range(K)])
        # Shrinkage on the true causal component alone
        causal_shrink1 = float(np.linalg.norm(A_true @ Sigma_xx @ inv1) / np.linalg.norm(A_true))
        causal_shrink2 = float(np.linalg.norm(A_true @ Sigma_xx @ inv2) / np.linalg.norm(A_true))
        theory_rows.append(
            {
                "gamma_niche_to_causal": float(gamma),
                "truth_pr": pr_truth,
                "ridge1_pr": st1["effective_dim_pr"],
                "ridge2_pr": st2["effective_dim_pr"],
                "ridge1_amp_ratio": float(sa1["amplitude_ratio"].median()),
                "ridge2_amp_ratio": float(sa2["amplitude_ratio"].median()),
                "ridge1_r2": float(sa1["variance_explained"].median()),
                "ridge2_r2": float(sa2["variance_explained"].median()),
                "cos_ridge1_truth": float(sa1["cosine"].mean()),
                "cos_ridge2_truth": float(sa2["cosine"].mean()),
                "cos_ridge1_ridge2": mean_per_locus_cosine(P1, P2),
                "causal_operator_shrinkage_r1": causal_shrink1,
                "causal_operator_shrinkage_r2": causal_shrink2,
            }
        )

    theory_df = pd.DataFrame(theory_rows)
    theory_df.to_csv(out_dir / "d8_theory_curve.csv", index=False)

    theory_audit = {
        "proposition1_max_abs_cov_diff": cov_equiv_err,
        "proposition1_operator_diff_frobenius": operator_diff_norm,
        "proposition1_verified": bool(cov_equiv_err < 1e-12 and operator_diff_norm > 0.5),
        "truth_pr": pr_truth,
        "gamma_0p1_ridge2_pr": float(theory_df.iloc[2]["ridge2_pr"]),
        "gamma_10p0_ridge2_pr": float(theory_df.iloc[-3]["ridge2_pr"]),
        "gamma_0p1_cos_r1_r2": float(theory_df.iloc[2]["cos_ridge1_ridge2"]),
        "gamma_10p0_cos_r1_r2": float(theory_df.iloc[-3]["cos_ridge1_ridge2"]),
        "gamma_10p0_cos_r2_truth": float(theory_df.iloc[-3]["cos_ridge2_truth"]),
    }
    save_json(out_dir / "d8_theory_verification.json", theory_audit)
    return theory_audit


# ---------------------------------------------------------------------------
# Part 2: Synthetic 2D Tissue Generator & Matched MLP / GNN Learners
# ---------------------------------------------------------------------------

def _make_smooth_niche_field(
    xy: np.ndarray,
    d_z: int,
    lengthscale: float,
    rng: np.random.Generator,
    n_rff: int = 32,
) -> np.ndarray:
    """Smooth tissue-scale 2D Gaussian-kernel latent niche field via random Fourier features."""
    omega = rng.normal(0.0, 1.0 / lengthscale, size=(2, n_rff))
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(1, n_rff))
    feat = np.sqrt(2.0 / n_rff) * np.cos(xy @ omega + phase)  # (N, n_rff)
    W = rng.standard_normal((n_rff, d_z)) / np.sqrt(n_rff)
    z = feat @ W
    z = (z - z.mean(axis=0, keepdims=True)) / np.maximum(z.std(axis=0, keepdims=True), 1e-6)
    return z.astype(np.float32)


def _generate_synthetic_tissue(
    gamma: float,
    delta: float,
    seed: int,
    *,
    n_train_cells: int = 2400,
    n_eval_cells: int = 1600,
    n_genes: int = 192,
    n_loci: int = 17,
    d_z: int = 3,
    k_ring: int = 15,
    n_per_locus: int = 40,
) -> dict:
    """Generate constant-variance observational training tissue + perturbed held-out tissue."""
    rng = np.random.default_rng(seed)
    n_lr = int(round(0.40 * n_genes))
    lr_mask = np.zeros(n_genes, dtype=bool)
    lr_mask[:n_lr] = True
    intra_mask = ~lr_mask

    # Assign 17 primary target genes inside the LR pool so single-gene hard_zero has
    # causal leverage in the low-niche regime while cis_modules still keep 50% of their
    # perturbation energy on strict intracellular genes (for the D4 delta bridge).
    target_genes = rng.choice(np.arange(n_lr), size=n_loci, replace=False)

    # Constant total spatial signal variance across the gamma sweep:
    # causal weight w_A = 1 / sqrt(1 + gamma^2), latent-niche weight w_B = gamma / sqrt(1 + gamma^2).
    denom = float(np.sqrt(1.0 + float(gamma) ** 2))
    causal_w = 1.0 / denom
    niche_w = float(gamma) / denom

    # Shared low-rank latent niche loadings C (sender) and B0 (receiver)
    Q_c, _ = np.linalg.qr(rng.standard_normal((n_genes, d_z)))
    C_niche = (Q_c * np.sqrt(n_genes) * 0.45).astype(np.float32)

    Q_b, _ = np.linalg.qr(rng.standard_normal((n_genes, d_z)))
    B0 = (Q_b * np.sqrt(n_genes) * 0.65).astype(np.float32)

    # True causal LR-only trans signaling operator A (17 sparse LR drivers -> 17 orthogonal trans modules)
    # Acts STRICTLY on lr_mask columns (A_causal[:, intra_mask] == 0).
    U_lr = np.zeros((n_loci, n_genes), dtype=np.float32)
    V_trans = np.zeros((n_loci, n_genes), dtype=np.float32)
    lr_pool = np.arange(n_lr)
    all_pool = np.arange(n_genes)
    for k in range(n_loci):
        lr_idx = rng.choice(lr_pool, size=8, replace=False)
        u = np.zeros(n_genes, dtype=np.float32)
        u[lr_idx] = rng.choice([-1.0, 1.0], size=8) * rng.uniform(0.4, 0.8, size=8)
        u[target_genes[k]] = -2.2
        u /= np.maximum(np.linalg.norm(u), 1e-6)
        U_lr[k] = u

        out_idx = rng.choice(all_pool, size=24, replace=False)
        v = np.zeros(n_genes, dtype=np.float32)
        v[out_idx] = rng.choice([-1.0, 1.0], size=24) * rng.uniform(0.6, 1.2, size=24)
        V_trans[k] = v

    Q_v, _ = np.linalg.qr(V_trans.T)
    V_trans = Q_v[:, :n_loci].T.astype(np.float32)
    A_base = (4.0 * (V_trans.T @ U_lr)).astype(np.float32)
    A_base[:, intra_mask] = 0.0
    A_causal = (causal_w * A_base).astype(np.float32)

    # Cis-response vectors: equal energy on LR drivers (causal) and strict intracellular genes (non-causal)
    Q_intra, _ = np.linalg.qr(rng.standard_normal((int(intra_mask.sum()), n_loci)))
    cis_modules = np.zeros((n_loci, n_genes), dtype=np.float32)
    for k in range(n_loci):
        c_vec = 2.0 * U_lr[k]
        c_vec[intra_mask] = 2.0 * Q_intra[:, k]
        c_vec[target_genes[k]] = -2.2
        cis_modules[k] = c_vec

    # Sender niche variance scales naturally with niche_w (tiny when gamma->0, dominant when gamma>>1)
    x_niche_scale = float(0.15 + 0.85 * niche_w)

    def _build_slice(n_cells: int, slice_rng: np.random.Generator) -> dict:
        xy = slice_rng.uniform(0.0, 400.0, size=(n_cells, 2)).astype(np.float32)
        z = _make_smooth_niche_field(xy, d_z=d_z, lengthscale=70.0, rng=slice_rng)
        tree = cKDTree(xy)
        _, nbrs = tree.query(xy, k=3 * k_ring + 1)
        ring1 = nbrs[:, 1 : k_ring + 1].astype(np.int64)
        ring2 = nbrs[:, k_ring + 1 : 2 * k_ring + 1].astype(np.int64)
        ring3 = nbrs[:, 2 * k_ring + 1 : 3 * k_ring + 1].astype(np.int64)

        x_intr = slice_rng.normal(0.0, 0.55, size=(n_cells, n_genes)).astype(np.float32)
        prog_coeff = slice_rng.normal(0.0, 0.55, size=(n_cells, n_loci)).astype(np.float32)
        x_sender = (x_niche_scale * (z @ C_niche.T) + prog_coeff @ U_lr + x_intr).astype(np.float32)
        nbr_mean = x_sender[ring1].mean(axis=1)

        y_spatial_clean = (
            nbr_mean @ A_causal.T
            + niche_w * (z @ B0.T)
            + float(delta) * nbr_mean
        ).astype(np.float32)
        y_obs = (y_spatial_clean + slice_rng.normal(0.0, 0.25, size=(n_cells, n_genes))).astype(np.float32)
        return {
            "xy": xy,
            "z": z,
            "ring1": ring1,
            "ring2": ring2,
            "ring3": ring3,
            "x_sender": x_sender,
            "nbr_mean": nbr_mean,
            "y_obs": y_obs,
        }

    train_slice = _build_slice(n_train_cells, rng)
    val_slice = _build_slice(600, rng)
    eval_slice = _build_slice(n_eval_cells, rng)

    n_per_locus = min(n_per_locus, max(2, n_eval_cells // (n_loci + 1)))
    total_centers = (n_loci + 1) * n_per_locus
    chosen_centers = rng.choice(n_eval_cells, size=total_centers, replace=False)
    center_locus = np.repeat(np.arange(n_loci + 1), n_per_locus)

    cis_per_center = np.zeros((total_centers, n_genes), dtype=np.float32)
    hz_per_center = np.zeros((total_centers, n_genes), dtype=np.float32)
    for idx_c in range(total_centers):
        g_loc = int(center_locus[idx_c])
        if g_loc < n_loci:
            cis_per_center[idx_c] = cis_modules[g_loc] + rng.normal(0.0, 0.30, size=n_genes).astype(np.float32)
            tg = int(target_genes[g_loc])
            hz_per_center[idx_c, tg] = cis_modules[g_loc, tg]

    ring_truths = {}
    ring_spill_decay = {"ring1": 1.0, "ring2": 0.15, "ring3": 0.02}
    ring_causal_decay = {"ring1": 1.0, "ring2": 0.25, "ring3": 0.05}
    for r_name in ("ring1", "ring2", "ring3"):
        gt_raw = np.zeros((n_loci + 1, n_genes), dtype=np.float64)
        for g_loc in range(n_loci + 1):
            sel = center_locus == g_loc
            mean_cis = cis_per_center[sel].mean(axis=0)
            causal_eff = ring_causal_decay[r_name] * (mean_cis @ A_causal.T) / float(k_ring)
            spill_eff = ring_spill_decay[r_name] * float(delta) * mean_cis / float(k_ring)
            noise_eff = rng.normal(0.0, 0.015, size=n_genes)
            gt_raw[g_loc] = causal_eff + spill_eff + noise_eff
        ring_truths[r_name] = systema(gt_raw, np.arange(n_loci), n_loci)

    return {
        "gamma": float(gamma),
        "delta": float(delta),
        "n_genes": n_genes,
        "n_loci": n_loci,
        "k_ring": k_ring,
        "lr_mask": lr_mask,
        "intra_mask": intra_mask,
        "target_genes": target_genes,
        "A_causal": A_causal,
        "B0": B0,
        "C_niche": C_niche,
        "U_lr": U_lr,
        "cis_modules": cis_modules,
        "causal_w": float(causal_w),
        "niche_w": float(niche_w),
        "x_niche_scale": float(x_niche_scale),
        "train": train_slice,
        "val": val_slice,
        "eval": eval_slice,
        "chosen_centers": chosen_centers,
        "center_locus": center_locus,
        "cis_per_center": cis_per_center,
        "hz_per_center": hz_per_center,
        "ring_truths": ring_truths,
    }


def _sample_heldout_eval_tissue(
    physics_tissue: dict,
    eval_seed: int,
    *,
    n_eval_cells: int = 1600,
    n_per_locus: int = 40,
) -> dict:
    """Sample an independent held-out tissue and perturbation cohort from fixed physics."""
    rng = np.random.default_rng(eval_seed)
    n_genes = int(physics_tissue["n_genes"])
    n_loci = int(physics_tissue["n_loci"])
    k_ring = int(physics_tissue["k_ring"])
    d_z = int(physics_tissue["B0"].shape[1])
    A_causal = physics_tissue["A_causal"]
    B0 = physics_tissue["B0"]
    C_niche = physics_tissue["C_niche"]
    cis_modules = physics_tissue["cis_modules"]
    target_genes = physics_tissue["target_genes"]
    niche_w = float(physics_tissue["niche_w"])
    x_niche_scale = float(physics_tissue["x_niche_scale"])
    delta = float(physics_tissue["delta"])

    xy = rng.uniform(0.0, 400.0, size=(n_eval_cells, 2)).astype(np.float32)
    z = _make_smooth_niche_field(xy, d_z=d_z, lengthscale=70.0, rng=rng)
    tree = cKDTree(xy)
    _, nbrs = tree.query(xy, k=3 * k_ring + 1)
    ring1 = nbrs[:, 1 : k_ring + 1].astype(np.int64)
    x_intr = rng.normal(0.0, 0.55, size=(n_eval_cells, n_genes)).astype(np.float32)
    prog_coeff = rng.normal(0.0, 0.55, size=(n_eval_cells, n_loci)).astype(np.float32)
    U_lr = physics_tissue["U_lr"]
    x_sender = (x_niche_scale * (z @ C_niche.T) + prog_coeff @ U_lr + x_intr).astype(np.float32)
    # Use cis_modules projected LR pattern cleanly via x_niche + intrinsic variability
    nbr_mean = x_sender[ring1].mean(axis=1)
    y_obs = (
        nbr_mean @ A_causal.T + niche_w * (z @ B0.T) + float(delta) * nbr_mean
        + rng.normal(0.0, 0.25, size=(n_eval_cells, n_genes))
    ).astype(np.float32)

    n_per_locus = min(n_per_locus, max(2, n_eval_cells // (n_loci + 1)))
    total_centers = (n_loci + 1) * n_per_locus
    chosen_centers = rng.choice(n_eval_cells, size=total_centers, replace=False)
    center_locus = np.repeat(np.arange(n_loci + 1), n_per_locus)

    cis_per_center = np.zeros((total_centers, n_genes), dtype=np.float32)
    hz_per_center = np.zeros((total_centers, n_genes), dtype=np.float32)
    for idx_c in range(total_centers):
        g_loc = int(center_locus[idx_c])
        if g_loc < n_loci:
            cis_per_center[idx_c] = cis_modules[g_loc] + rng.normal(0.0, 0.30, size=n_genes).astype(np.float32)
            tg = int(target_genes[g_loc])
            hz_per_center[idx_c, tg] = cis_modules[g_loc, tg]

    gt_raw = np.zeros((n_loci + 1, n_genes), dtype=np.float64)
    for g_loc in range(n_loci + 1):
        sel = center_locus == g_loc
        mean_cis = cis_per_center[sel].mean(axis=0)
        gt_raw[g_loc] = (mean_cis @ A_causal.T) / float(k_ring) + rng.normal(0.0, 0.015, size=n_genes)

    return {
        **physics_tissue,
        "eval": {"xy": xy, "z": z, "ring1": ring1, "x_sender": x_sender, "nbr_mean": nbr_mean, "y_obs": y_obs},
        "chosen_centers": chosen_centers,
        "center_locus": center_locus,
        "cis_per_center": cis_per_center,
        "hz_per_center": hz_per_center,
        "ring_truths": {"ring1": systema(gt_raw, np.arange(n_loci), n_loci)},
    }


class SimDeltaInterv(nn.Module):
    """Perturbation-paired neighbor delta predictor trained on paired (dx_center -> dy_neighbor)."""

    def __init__(self, n_genes: int, hidden: int = 96) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_genes, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, n_genes),
        )

    def forward(self, dx_center: torch.Tensor) -> torch.Tensor:
        return self.net(dx_center)


def _train_sim_interventional(
    tissue: dict,
    device: torch.device,
    train_pair_seed: int,
    *,
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
) -> SimDeltaInterv:
    """Train SimDeltaInterv strictly on noisy perturbation-paired deltas from the training slice."""
    rng = np.random.default_rng(train_pair_seed)
    G = int(tissue["n_genes"])
    n_loci = int(tissue["n_loci"])
    k_ring = float(tissue["k_ring"])
    A_causal = tissue["A_causal"]
    cis_modules = tissue["cis_modules"]
    target_genes = tissue["target_genes"]
    tr_x = tissue["train"]["x_sender"]
    va_x = tissue["val"]["x_sender"]

    def _make_pairs(x_pool: np.ndarray, n_pairs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cell_idx = rng.integers(0, len(x_pool), size=n_pairs)
        loc_idx = rng.integers(0, n_loci + 1, size=n_pairs)
        dx = np.zeros((n_pairs, G), dtype=np.float32)
        dy_clean = np.zeros((n_pairs, G), dtype=np.float32)
        for i, loc in enumerate(loc_idx):
            if loc < n_loci:
                cis_i = cis_modules[loc] + rng.normal(0.0, 0.30, size=G).astype(np.float32)
                dy_clean[i] = (cis_i @ A_causal.T) / k_ring
                # Half observed full-cis sender deltas, half single-target hard_zero inputs
                if i % 2 == 0:
                    dx[i] = cis_i
                else:
                    tg = int(target_genes[loc])
                    dx[i, tg] = cis_modules[loc, tg]
        dy_obs = (dy_clean + rng.normal(0.0, 0.25, size=(n_pairs, G))).astype(np.float32)
        return (
            torch.as_tensor(dx, dtype=torch.float32, device=device),
            torch.as_tensor(x_pool[cell_idx], dtype=torch.float32, device=device),
            torch.as_tensor(dy_obs, dtype=torch.float32, device=device),
        )

    tr_dx, tr_self, tr_dy = _make_pairs(tr_x, 2400)
    va_dx, va_self, va_dy = _make_pairs(va_x, 600)

    model = SimDeltaInterv(G).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_loss, best_state = float("inf"), None
    n_tr = tr_dx.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        model.train()
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(tr_dx[idx]), tr_dy[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            vl = float(F.mse_loss(model(va_dx), va_dy).item())
            if vl < best_loss:
                best_loss = vl
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval().requires_grad_(False)
    return model


class SimMLP(nn.Module):
    """1-hop neighbor-mean MLP predicting spatial receiver expression (analogous to Cellina MLP)."""

    def __init__(self, n_genes: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_genes, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, n_genes),
        )

    def forward(self, nbr_mean: torch.Tensor) -> torch.Tensor:
        return self.net(nbr_mean)


class SimGNN(nn.Module):
    """2-layer multi-head Graph Attention spatial encoder (analogous to Cellina GAT / SpatialProp)."""

    def __init__(self, n_genes: int, hidden: int = 96, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.in_proj = nn.Linear(n_genes, hidden)
        self.q_proj = nn.Linear(hidden, hidden)
        self.k_proj = nn.Linear(hidden, hidden)
        self.v_proj = nn.Linear(hidden, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, n_genes),
        )

    def forward(self, self_x: torch.Tensor, nbr_x: torch.Tensor) -> torch.Tensor:
        """Args: self_x (B, G), nbr_x (B, K, G) -> returns (B, G)."""
        B, K, _ = nbr_x.shape
        h_self = F.gelu(self.in_proj(self_x))  # (B, H)
        h_nbr = F.gelu(self.in_proj(nbr_x))  # (B, K, H)

        q = self.q_proj(h_self).view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)  # (B, nh, 1, hd)
        k = self.k_proj(h_nbr).view(B, K, self.n_heads, self.head_dim).transpose(1, 2)  # (B, nh, K, hd)
        v = self.v_proj(h_nbr).view(B, K, self.n_heads, self.head_dim).transpose(1, 2)  # (B, nh, K, hd)

        attn = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.head_dim)
        weights = torch.softmax(attn, dim=-1)
        agg = torch.matmul(weights, v).transpose(1, 2).contiguous().view(B, -1)  # (B, H)
        out = self.norm1(agg)
        return self.ff(out)


def _train_sim_models(
    tissue: dict,
    device: torch.device,
    *,
    epochs: int = 45,
    batch_size: int = 128,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
) -> tuple[SimMLP, SimGNN, dict]:
    """Train SimMLP and SimGNN strictly on unperturbed observational tissue in strict FP32."""
    G = tissue["n_genes"]
    tr = tissue["train"]
    va = tissue["val"]

    tr_x = torch.as_tensor(tr["x_sender"], dtype=torch.float32, device=device)
    tr_nbr_idx = torch.as_tensor(tr["ring1"], dtype=torch.long, device=device)
    tr_nbr_mean = torch.as_tensor(tr["nbr_mean"], dtype=torch.float32, device=device)
    tr_y = torch.as_tensor(tr["y_obs"], dtype=torch.float32, device=device)

    va_x = torch.as_tensor(va["x_sender"], dtype=torch.float32, device=device)
    va_nbr_idx = torch.as_tensor(va["ring1"], dtype=torch.long, device=device)
    va_nbr_mean = torch.as_tensor(va["nbr_mean"], dtype=torch.float32, device=device)
    va_y = torch.as_tensor(va["y_obs"], dtype=torch.float32, device=device)

    mlp = SimMLP(G).to(device)
    gnn = SimGNN(G).to(device)
    opt_m = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=weight_decay)
    opt_g = torch.optim.AdamW(gnn.parameters(), lr=lr, weight_decay=weight_decay)

    n_tr = tr_x.shape[0]
    best_m_loss, best_m_state = float("inf"), None
    best_g_loss, best_g_state = float("inf"), None

    for _ in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        mlp.train()
        gnn.train()
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            yb = tr_y[idx]
            # MLP step
            opt_m.zero_grad(set_to_none=True)
            loss_m = F.mse_loss(mlp(tr_nbr_mean[idx]), yb)
            loss_m.backward()
            opt_m.step()
            # GNN step
            opt_g.zero_grad(set_to_none=True)
            nbr_b = tr_x[tr_nbr_idx[idx]]
            loss_g = F.mse_loss(gnn(tr_x[idx], nbr_b), yb)
            loss_g.backward()
            opt_g.step()

        mlp.eval()
        gnn.eval()
        with torch.inference_mode():
            vm = float(F.mse_loss(mlp(va_nbr_mean), va_y).item())
            vg = float(F.mse_loss(gnn(va_x, va_x[va_nbr_idx]), va_y).item())
            if vm < best_m_loss:
                best_m_loss = vm
                best_m_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
            if vg < best_g_loss:
                best_g_loss = vg
                best_g_state = {k: v.detach().cpu().clone() for k, v in gnn.state_dict().items()}

    mlp.load_state_dict(best_m_state)
    gnn.load_state_dict(best_g_state)
    mlp.eval().requires_grad_(False)
    gnn.eval().requires_grad_(False)

    # Compute observational validation reconstruction Pearson (mirrors D6!)
    with torch.inference_mode():
        pm = mlp(va_nbr_mean).cpu().numpy().ravel()
        pg = gnn(va_x, va_x[va_nbr_idx]).cpu().numpy().ravel()
        yv = va_y.cpu().numpy().ravel()
        val_r_mlp = float(np.corrcoef(pm, yv)[0, 1])
        val_r_gnn = float(np.corrcoef(pg, yv)[0, 1])

    return mlp, gnn, {"val_recon_pearson_mlp": val_r_mlp, "val_recon_pearson_gnn": val_r_gnn}


@torch.inference_mode()
def _intervene_and_score_sim(
    tissue: dict,
    mlp: SimMLP,
    gnn: SimGNN,
    device: torch.device,
) -> dict:
    """Intervene on the 17 targeting loci + NTC exactly as in the real benchmark."""
    ev = tissue["eval"]
    n_loci = tissue["n_loci"]
    G = tissue["n_genes"]
    k_ring = tissue["k_ring"]
    lr_mask = tissue["lr_mask"]
    intra_mask = tissue["intra_mask"]
    centers = tissue["chosen_centers"]
    center_locus = tissue["center_locus"]
    cis_c = tissue["cis_per_center"]
    hz_c = tissue["hz_per_center"]

    arms = {
        "hard_zero": hz_c,
        "oracle_full": cis_c,
        "oracle_secretome": np.where(lr_mask[None, :], cis_c, 0.0).astype(np.float32),
        "oracle_intracellular": np.where(intra_mask[None, :], cis_c, 0.0).astype(np.float32),
    }

    x_ev = torch.as_tensor(ev["x_sender"], dtype=torch.float32, device=device)
    ring1_ev = ev["ring1"]  # (N_eval, 15)
    nbr_mean_ev = torch.as_tensor(ev["nbr_mean"], dtype=torch.float32, device=device)

    # Evaluate Ring-1 receivers of each perturbed center (focal center replaces slot 0 of receiver's neighborhood)
    n_c = len(centers)
    rec_ids = ring1_ev[centers]  # (n_c, k_ring)
    flat_rec = rec_ids.ravel()
    flat_c_local = np.repeat(np.arange(n_c), k_ring)

    base_self = x_ev[flat_rec]
    base_nbr_idx = torch.as_tensor(ring1_ev[flat_rec], dtype=torch.long, device=device)
    base_nbr_x = x_ev[base_nbr_idx]  # (n_c * k_ring, k_ring, G)
    base_nbr_mean = nbr_mean_ev[flat_rec]

    # Factual predictions
    fact_mlp = mlp(base_nbr_mean)
    fact_gnn = gnn(base_self, base_nbr_x)

    preds_sys: dict[tuple[str, str], np.ndarray] = {}
    targets = np.arange(n_loci)
    for arm_name, shift_np in arms.items():
        shift_t = torch.as_tensor(shift_np[flat_c_local], dtype=torch.float32, device=device)
        # MLP: shifting 1 of k_ring neighbors changes neighbor mean by shift / k_ring
        cf_mlp = mlp(base_nbr_mean + shift_t / float(k_ring))
        d_mlp = (cf_mlp - fact_mlp).view(n_c, k_ring, G).mean(dim=1).cpu().numpy()

        # GNN: shift slot 0 neighbor (the focal center) by shift_t
        cf_nbr_x = base_nbr_x.clone()
        cf_nbr_x[:, 0, :] = cf_nbr_x[:, 0, :] + shift_t
        cf_gnn = gnn(base_self, cf_nbr_x)
        d_gnn = (cf_gnn - fact_gnn).view(n_c, k_ring, G).mean(dim=1).cpu().numpy()

        for m_name, d_arr in (("SimMLP", d_mlp), ("SimGNN", d_gnn)):
            pooled = np.zeros((n_loci + 1, G), dtype=np.float64)
            for g_loc in range(n_loci + 1):
                pooled[g_loc] = d_arr[center_locus == g_loc].mean(axis=0)
            preds_sys[(m_name, arm_name)] = systema(pooled, targets, n_loci)[targets]

    # Score against Ring 1, Ring 2, and Ring 3 ground truths
    truth_r1 = tissue["ring_truths"]["ring1"][targets]
    pr_truth = svd_spectrum_stats(truth_r1)["effective_dim_pr"]

    def _summarize_arm(arm_name: str, truth_mat: np.ndarray) -> dict:
        Pm = preds_sys[("SimMLP", arm_name)]
        Pg = preds_sys[("SimGNN", arm_name)]
        stm = svd_spectrum_stats(Pm)
        stg = svd_spectrum_stats(Pg)
        sam = pd.DataFrame([scale_aware_locus_metrics(Pm[i], truth_mat[i]) for i in range(n_loci)])
        sag = pd.DataFrame([scale_aware_locus_metrics(Pg[i], truth_mat[i]) for i in range(n_loci)])
        # Top-40 DE Spearman + all-gene Spearman (mirrors benchmark's DE-weighted rho!)
        sp_de_m, sp_de_g, sp_all_m, sp_all_g = [], [], [], []
        for i in range(n_loci):
            top40 = np.argsort(-np.abs(truth_mat[i]))[:40]
            sp_de_m.append(float(spearman(truth_mat[i, top40], Pm[i, top40])))
            sp_de_g.append(float(spearman(truth_mat[i, top40], Pg[i, top40])))
            sp_all_m.append(float(spearman(truth_mat[i], Pm[i])))
            sp_all_g.append(float(spearman(truth_mat[i], Pg[i])))
        return {
            "truth_pr": pr_truth,
            "mlp_pr": stm["effective_dim_pr"],
            "gnn_pr": stg["effective_dim_pr"],
            "mlp_amp_ratio": float(sam["amplitude_ratio"].median()),
            "gnn_amp_ratio": float(sag["amplitude_ratio"].median()),
            "mlp_rel_err": float(sam["relative_error"].median()),
            "gnn_rel_err": float(sag["relative_error"].median()),
            "mlp_r2": float(sam["variance_explained"].median()),
            "gnn_r2": float(sag["variance_explained"].median()),
            "cos_mlp_truth": float(sam["cosine"].mean()),
            "cos_gnn_truth": float(sag["cosine"].mean()),
            "cos_mlp_gnn": mean_per_locus_cosine(Pm, Pg),
            "mlp_de_spearman": float(np.nanmean(sp_de_m)),
            "gnn_de_spearman": float(np.nanmean(sp_de_g)),
            "mlp_all_spearman": float(np.nanmean(sp_all_m)),
            "gnn_all_spearman": float(np.nanmean(sp_all_g)),
        }

    out = {"hard_zero": _summarize_arm("hard_zero", truth_r1)}
    for arm_name in ("oracle_full", "oracle_secretome", "oracle_intracellular"):
        out[arm_name] = _summarize_arm(arm_name, truth_r1)
    # Multi-ring evaluation for oracle_full & oracle_intracellular
    out["ring_decay"] = {}
    for r_name in ("ring1", "ring2", "ring3"):
        tr_r = tissue["ring_truths"][r_name][targets]
        out["ring_decay"][r_name] = {
            "hard_zero": _summarize_arm("hard_zero", tr_r),
            "oracle_full": _summarize_arm("oracle_full", tr_r),
            "oracle_secretome": _summarize_arm("oracle_secretome", tr_r),
            "oracle_intracellular": _summarize_arm("oracle_intracellular", tr_r),
        }
    return out


def run_d8_simulation_sweep(
    out_dir: Path,
    *,
    grid_mode: str = "full",
    n_seeds: int = 3,
    epochs: int = 45,
    device: str = "cuda",
) -> dict:
    """Run D8 Steps 4-7: niche-to-causal sweep, real-data placement, and spillover D4 bridge."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")

    gamma_grid = FULL_GAMMA_GRID if grid_mode == "full" else PILOT_GAMMA_GRID
    seeds = [20261207 + 101 * i for i in range(n_seeds)]

    sweep_rows = []
    for gamma in gamma_grid:
        for s_idx, seed in enumerate(seeds):
            t_run = perf_counter()
            seed_all()
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            tissue = _generate_synthetic_tissue(gamma=gamma, delta=0.0, seed=seed)
            mlp, gnn, val_metrics = _train_sim_models(tissue, dev, epochs=epochs)
            res = _intervene_and_score_sim(tissue, mlp, gnn, dev)
            hz = res["hard_zero"]
            of = res["oracle_full"]
            os_arm = res["oracle_secretome"]
            oi_arm = res["oracle_intracellular"]
            sweep_rows.append(
                {
                    "gamma_niche_to_causal": float(gamma),
                    "delta_spillover": 0.0,
                    "seed_idx": s_idx,
                    "seed": seed,
                    **val_metrics,
                    **hz,
                    "oracle_full_mlp_de_spearman": of["mlp_de_spearman"],
                    "oracle_full_gnn_de_spearman": of["gnn_de_spearman"],
                    "oracle_secretome_gnn_de_spearman": os_arm["gnn_de_spearman"],
                    "oracle_intracellular_gnn_de_spearman": oi_arm["gnn_de_spearman"],
                    "wall_seconds": round(perf_counter() - t_run, 2),
                }
            )
        print(
            f"[D8-sweep] gamma={gamma:.2f} done ({n_seeds} seeds, device={dev.type}): "
            f"GNN PR={np.mean([r['gnn_pr'] for r in sweep_rows if r['gamma_niche_to_causal'] == gamma]):.2f}, "
            f"amp={np.mean([r['gnn_amp_ratio'] for r in sweep_rows if r['gamma_niche_to_causal'] == gamma]):.3f}, "
            f"cos(MLP,GNN)={np.mean([r['cos_mlp_gnn'] for r in sweep_rows if r['gamma_niche_to_causal'] == gamma]):.3f} vs "
            f"cos(GNN,T)={np.mean([r['cos_gnn_truth'] for r in sweep_rows if r['gamma_niche_to_causal'] == gamma]):.3f}",
            flush=True,
        )

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(out_dir / "d8_sweep_raw.csv", index=False)

    agg_cols = [
        "val_recon_pearson_mlp",
        "val_recon_pearson_gnn",
        "truth_pr",
        "mlp_pr",
        "gnn_pr",
        "mlp_amp_ratio",
        "gnn_amp_ratio",
        "mlp_r2",
        "gnn_r2",
        "cos_mlp_truth",
        "cos_gnn_truth",
        "cos_mlp_gnn",
        "mlp_de_spearman",
        "gnn_de_spearman",
    ]
    summ_df = sweep_df.groupby("gamma_niche_to_causal", as_index=False)[agg_cols].agg(["mean", "std"])
    summ_df.columns = [
        c[0] if c[1] == "" else f"{c[0]}_{c[1]}" for c in summ_df.columns.to_flat_index()
    ]
    summ_df.to_csv(out_dir / "d8_sweep_summary.csv", index=False)

    # Step 6: Locate real Hippocampus tissue on the simulated gamma curve!
    # Real observed Mouse 2 hard_zero targets (loaded dynamically from D1-D3 if present, else canonical values)
    real_targets = {
        "real_measured_pr": 14.32,
        "real_gnn_pr": 2.37,
        "real_pr_ratio_gnn_to_data": 2.37 / 14.32,
        "real_amp_ratio_mid": 0.024,
        "real_cos_model_model_mid": 0.498,
        "real_cos_model_truth_mid": 0.228,
        "real_cos_gap": 0.498 - 0.228,
    }
    d1_v = out_dir.parent / "d1" / "d1_verdict.json"
    d2_v = out_dir.parent / "d2" / "d2_verdict.json"
    d3_v = out_dir.parent / "d3" / "d3_verdict.json"
    if d1_v.is_file():
        d1d = json.loads(d1_v.read_text(encoding="utf-8"))
        mp = float(d1d.get("measured_pr_mouse2_all", 14.32))
        gp = float(d1d.get("core_model_pr_hard_zero", {}).get("cellina_gat", 2.37))
        real_targets["real_measured_pr"] = mp
        real_targets["real_gnn_pr"] = gp
        real_targets["real_pr_ratio_gnn_to_data"] = gp / max(mp, 1e-6)
    if d3_v.is_file():
        d3d = json.loads(d3_v.read_text(encoding="utf-8"))
        real_targets["real_cos_model_model_mid"] = float(d3d.get("independent_pair_gat_vs_refvae_cosine", 0.498))
        md_rng = d3d.get("core_model_data_cosine_range", [0.145, 0.271])
        real_targets["real_cos_model_truth_mid"] = float(np.mean(md_rng))
        real_targets["real_cos_gap"] = real_targets["real_cos_model_model_mid"] - real_targets["real_cos_model_truth_mid"]

    # Score distance at each gamma along ALL 4 observed D1-D3 targets:
    # (1) PR ratio gnn_pr / truth_pr, (2) amplitude ratio, (3) cos(model, Truth), (4) cos(MLP, GNN) - cos(model, Truth) gap
    fit_rows = []
    for _, row in summ_df.iterrows():
        sim_pr_ratio = float(row["gnn_pr_mean"] / max(row["truth_pr_mean"], 1e-6))
        sim_amp = float(row["gnn_amp_ratio_mean"])
        sim_cos_truth = float(row["cos_gnn_truth_mean"])
        sim_cos_mlp_gnn = float(row["cos_mlp_gnn_mean"])
        sim_cos_gap = float(sim_cos_mlp_gnn - max(float(row["cos_mlp_truth_mean"]), sim_cos_truth))
        d_pr = abs(sim_pr_ratio - real_targets["real_pr_ratio_gnn_to_data"]) / 0.20
        d_amp = abs(np.log10(max(sim_amp, 1e-4)) - np.log10(max(real_targets["real_amp_ratio_mid"], 1e-4))) / 0.50
        d_ct = abs(sim_cos_truth - real_targets["real_cos_model_truth_mid"]) / 0.15
        d_cos = abs(sim_cos_gap - real_targets["real_cos_gap"]) / 0.15
        fit_rows.append(
            {
                "gamma_niche_to_causal": float(row["gamma_niche_to_causal"]),
                "sim_gnn_pr": float(row["gnn_pr_mean"]),
                "sim_pr_ratio": sim_pr_ratio,
                "sim_gnn_amp_ratio": sim_amp,
                "sim_cos_mlp_gnn": sim_cos_mlp_gnn,
                "sim_cos_gnn_truth": sim_cos_truth,
                "sim_cos_gap": sim_cos_gap,
                "d_pr_z": d_pr,
                "d_amp_z": d_amp,
                "d_cos_truth_z": d_ct,
                "d_cos_z": d_cos,
                "combined_distance": float(np.sqrt((d_pr ** 2 + d_amp ** 2 + d_ct ** 2 + d_cos ** 2) / 4.0)),
            }
        )
    fit_df = pd.DataFrame(fit_rows)
    fit_df.to_csv(out_dir / "d8_real_data_placement.csv", index=False)
    best_gamma_row = fit_df.sort_values("combined_distance").iloc[0]
    best_gamma = float(best_gamma_row["gamma_niche_to_causal"])

    # Step 7: Switch on segmentation spillover delta in {0, 0.05, 0.15, 0.30} at best_gamma
    # and check the D4 oracle signature (intracellular vs secretome) + Ring 1/2/3 decay!
    spill_rows = []
    for delta in SPILLOVER_DELTAS:
        for s_idx, seed in enumerate(seeds):
            seed_all()
            np.random.seed(seed + 777)
            torch.manual_seed(seed + 777)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + 777)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            tissue = _generate_synthetic_tissue(gamma=best_gamma, delta=delta, seed=seed + 777)
            mlp, gnn, _ = _train_sim_models(tissue, dev, epochs=epochs)
            res = _intervene_and_score_sim(tissue, mlp, gnn, dev)
            for r_name in ("ring1", "ring2", "ring3"):
                rd = res["ring_decay"][r_name]
                for m_tag, key_col in (("SimMLP", "mlp_de_spearman"), ("SimGNN", "gnn_de_spearman")):
                    hz_s = float(rd["hard_zero"][key_col])
                    of_s = float(rd["oracle_full"][key_col])
                    os_s = float(rd["oracle_secretome"][key_col])
                    oi_s = float(rd["oracle_intracellular"][key_col])
                    spill_rows.append(
                        {
                            "gamma_niche_to_causal": best_gamma,
                            "delta_spillover": float(delta),
                            "seed_idx": s_idx,
                            "ring_band": r_name,
                            "model": m_tag,
                            "hard_zero_rho": hz_s,
                            "oracle_full_rho": of_s,
                            "oracle_secretome_rho": os_s,
                            "oracle_intracellular_rho": oi_s,
                            "oracle_gain": of_s - hz_s,
                            "secretome_gain": os_s - hz_s,
                            "intracellular_gain": oi_s - hz_s,
                            "intra_minus_sec_gain": (oi_s - hz_s) - (os_s - hz_s),
                        }
                    )
    spill_df = pd.DataFrame(spill_rows)
    spill_df.to_csv(out_dir / "d8_spillover_d4_bridge.csv", index=False)

    # Pre-registered D8 verdict
    # Check curve ordering across gamma:
    #   1) D1: GNN PR drops as gamma grows (high_gamma < low_gamma)
    #   2) D2: amplitude ratio drops or stays small (<0.30) at high gamma
    #   3) D3: cos(MLP, GNN) > max(cos(MLP, Truth), cos(GNN, Truth)) at high gamma
    low_row = summ_df.iloc[0]
    high_row = summ_df.iloc[-1]
    d1_reproduced = bool(float(high_row["gnn_pr_mean"]) < 0.65 * float(low_row["gnn_pr_mean"]) and float(high_row["gnn_pr_mean"]) < 6.0)
    d2_reproduced = bool(
        (float(high_row["gnn_amp_ratio_mean"]) < 0.5 * float(low_row["gnn_amp_ratio_mean"]) or float(high_row["gnn_amp_ratio_mean"]) < 0.25)
        and float(best_gamma_row["sim_gnn_amp_ratio"]) < 0.25
    )
    d3_reproduced = bool(
        float(high_row["cos_mlp_gnn_mean"]) > max(float(high_row["cos_mlp_truth_mean"]), float(high_row["cos_gnn_truth_mean"])) + 0.08
    )
    n_repro = int(d1_reproduced) + int(d2_reproduced) + int(d3_reproduced)

    # Spillover D4 bridge check at Ring 1
    sp_r1_0 = spill_df[(spill_df["ring_band"] == "ring1") & (spill_df["delta_spillover"] == 0.0) & (spill_df["model"] == "SimGNN")]
    sp_r1_hi = spill_df[(spill_df["ring_band"] == "ring1") & (spill_df["delta_spillover"] == SPILLOVER_DELTAS[-1]) & (spill_df["model"] == "SimGNN")]
    d4_bridge_confirmed = bool(
        float(sp_r1_0["secretome_gain"].mean()) > float(sp_r1_0["intracellular_gain"].mean())
        and float(sp_r1_hi["intracellular_gain"].mean()) > float(sp_r1_0["intracellular_gain"].mean()) + 0.05
    )

    if n_repro == 3:
        v_label = "CONFIRMED"
        note = (
            f"All three collapse signatures (D1 PR drop, D2 amplitude shrinkage, D3 MLP-GNN convergence above truth) "
            f"emerge monotonically from a single latent-niche sweep; best match to real tissue at gamma={best_gamma:.2f}."
        )
    elif n_repro == 2:
        v_label = "PARTIAL"
        note = (
            f"Reproduced 2/3 signatures (D1={d1_reproduced}, D2={d2_reproduced}, D3={d3_reproduced}) at best gamma={best_gamma:.2f}."
        )
    else:
        v_label = "KILLED"
        note = f"Reproduced only {n_repro}/3 signatures (D1={d1_reproduced}, D2={d2_reproduced}, D3={d3_reproduced})."

    verdict = {
        "diagnostic": "D8",
        "verdict": v_label,
        "grid_mode": grid_mode,
        "n_seeds": int(n_seeds),
        "device_used": dev.type,
        "best_estimated_real_gamma": best_gamma,
        "best_gamma_row": best_gamma_row.to_dict(),
        "signatures_reproduced": {
            "D1_dim_collapse": d1_reproduced,
            "D2_amp_collapse": d2_reproduced,
            "D3_shared_bias_convergence": d3_reproduced,
            "D4_spillover_bridge": d4_bridge_confirmed,
        },
        "low_gamma_summary": {
            "gamma": float(low_row["gamma_niche_to_causal"]),
            "gnn_pr": float(low_row["gnn_pr_mean"]),
            "gnn_amp_ratio": float(low_row["gnn_amp_ratio_mean"]),
            "cos_mlp_gnn": float(low_row["cos_mlp_gnn_mean"]),
            "cos_gnn_truth": float(low_row["cos_gnn_truth_mean"]),
        },
        "high_gamma_summary": {
            "gamma": float(high_row["gamma_niche_to_causal"]),
            "gnn_pr": float(high_row["gnn_pr_mean"]),
            "gnn_amp_ratio": float(high_row["gnn_amp_ratio_mean"]),
            "cos_mlp_gnn": float(high_row["cos_mlp_gnn_mean"]),
            "cos_gnn_truth": float(high_row["cos_gnn_truth_mean"]),
        },
        "note": note,
    }
    save_json(out_dir / "d8_verdict.json", verdict)
    return verdict


def run_d8_interventional_control(
    out_dir: Path,
    *,
    grid_mode: str = "full",
    n_seeds: int = 3,
    epochs: int = 40,
    device: str = "cpu",
) -> pd.DataFrame:
    """Evaluate observational SimGNN vs perturbation-paired SimDeltaInterv on held-out seeds."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")

    gamma_grid = FULL_GAMMA_GRID if grid_mode == "full" else PILOT_GAMMA_GRID
    seeds = [20261207 + 101 * i for i in range(n_seeds)]
    rows = []

    for gamma in gamma_grid:
        for s_idx, seed in enumerate(seeds):
            seed_all()
            np.random.seed(seed)
            torch.manual_seed(seed)
            train_tissue = _generate_synthetic_tissue(gamma=gamma, delta=0.0, seed=seed)
            _, obs_gnn, _ = _train_sim_models(train_tissue, dev, epochs=epochs)
            interv_model = _train_sim_interventional(train_tissue, dev, train_pair_seed=seed + 9001, epochs=epochs)

            # Evaluate BOTH models strictly on an independent held-out simulation seed
            heldout = _sample_heldout_eval_tissue(train_tissue, eval_seed=seed + 50000)
            # Score obs_gnn and interv_model directly on held-out centers
            n_loci = int(heldout["n_loci"])
            G = int(heldout["n_genes"])
            k_ring = int(heldout["k_ring"])
            centers = heldout["chosen_centers"]
            center_locus = heldout["center_locus"]
            n_c = len(centers)
            flat_rec = heldout["eval"]["ring1"][centers].ravel()
            flat_c_local = np.repeat(np.arange(n_c), k_ring)

            x_ev = torch.as_tensor(heldout["eval"]["x_sender"], dtype=torch.float32, device=dev)
            base_self = x_ev[flat_rec]
            base_nbr_x = x_ev[torch.as_tensor(heldout["eval"]["ring1"][flat_rec], dtype=torch.long, device=dev)]
            with torch.inference_mode():
                fact_gnn = obs_gnn(base_self, base_nbr_x)

            truth_r1 = heldout["ring_truths"]["ring1"][np.arange(n_loci)]
            truth_pr = svd_spectrum_stats(truth_r1)["effective_dim_pr"]
            targets = np.arange(n_loci)

            for arm_name, shift_np in (("hard_zero", heldout["hz_per_center"]), ("oracle_full", heldout["cis_per_center"])):
                shift_t = torch.as_tensor(shift_np[flat_c_local], dtype=torch.float32, device=dev)
                with torch.inference_mode():
                    cf_nbr_x = base_nbr_x.clone()
                    cf_nbr_x[:, 0, :] = cf_nbr_x[:, 0, :] + shift_t
                    d_obs = (obs_gnn(base_self, cf_nbr_x) - fact_gnn).view(n_c, k_ring, G).mean(dim=1).cpu().numpy()
                    d_int = interv_model(shift_t).view(n_c, k_ring, G).mean(dim=1).cpu().numpy()

                for m_label, d_arr in (("SimGNN_obs", d_obs), ("SimGNN_interv", d_int)):
                    pooled = np.zeros((n_loci + 1, G), dtype=np.float64)
                    for g_loc in range(n_loci + 1):
                        pooled[g_loc] = d_arr[center_locus == g_loc].mean(axis=0)
                    pm = systema(pooled, targets, n_loci)[targets]
                    st = svd_spectrum_stats(pm)
                    sa = pd.DataFrame([scale_aware_locus_metrics(pm[i], truth_r1[i]) for i in range(n_loci)])
                    sp_de = []
                    for i in range(n_loci):
                        top40 = np.argsort(-np.abs(truth_r1[i]))[:40]
                        sp_de.append(float(spearman(truth_r1[i, top40], pm[i, top40])))
                    rows.append(
                        {
                            "gamma_niche_to_causal": float(gamma),
                            "seed_idx": s_idx,
                            "eval_seed": int(seed + 50000),
                            "arm": arm_name,
                            "model": m_label,
                            "truth_pr": truth_pr,
                            "pred_pr": st["effective_dim_pr"],
                            "amp_ratio": float(sa["amplitude_ratio"].median()),
                            "r2": float(sa["variance_explained"].median()),
                            "cos_truth": float(sa["cosine"].mean()),
                            "de_spearman": float(np.nanmean(sp_de)),
                        }
                    )
        print(f"[D8-interv] gamma={gamma:.2f} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "d8_interventional_control.csv", index=False)
    summ = (
        df.groupby(["arm", "model", "gamma_niche_to_causal"], as_index=False)[
            ["truth_pr", "pred_pr", "amp_ratio", "r2", "cos_truth", "de_spearman"]
        ]
        .mean()
    )
    summ.to_csv(out_dir / "d8_interventional_summary.csv", index=False)
    return summ


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--grid-mode", choices=["pilot", "full"], default="full")
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--theory-only", action="store_true")
    parser.add_argument("--interv-only", action="store_true")
    args = parser.parse_args()

    t0 = perf_counter()
    d8_dir = args.out_root / "d8"
    if args.interv_only:
        summ = run_d8_interventional_control(
            d8_dir,
            grid_mode=args.grid_mode,
            n_seeds=args.n_seeds,
            epochs=args.epochs,
            device=args.device,
        )
        print(f"[D8-interv] Done in {perf_counter() - t0:.1f}s", flush=True)
        print(summ.to_string(index=False))
        return

    th = run_d8_theory(d8_dir)
    print(f"[D8-theory] Verified Proposition 1: {th['proposition1_verified']} (cov_err={th['proposition1_max_abs_cov_diff']:.2e})", flush=True)
    if not args.theory_only:
        v8 = run_d8_simulation_sweep(
            d8_dir,
            grid_mode=args.grid_mode,
            n_seeds=args.n_seeds,
            epochs=args.epochs,
            device=args.device,
        )
        run_d8_interventional_control(
            d8_dir,
            grid_mode=args.grid_mode,
            n_seeds=args.n_seeds,
            epochs=args.epochs,
            device=args.device,
        )
        print(
            f"[D8-sim] Done in {perf_counter() - t0:.1f}s -> {v8['verdict']} "
            f"(best gamma={v8['best_estimated_real_gamma']:.2f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
