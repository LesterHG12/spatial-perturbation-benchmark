"""Unified D1-D8 Verdict Board, Paper Summary, and 4 Storyboard Figures.

Reads outputs produced by ``src.limits_d1_d3_d7``, ``src.limits_d4_d5_d6``, and
``src.limits_d8_identifiability`` under ``outputs/limits_study/d1_d8/``,
evaluates the pre-registered Day-2 Decision Point and full D1-D8 verdict board,
and renders publication-ready PNG (300 DPI) + PDF figures.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(".cache/numba").resolve()))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:  # pragma: no cover - optional on minimal GPU images
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    HAS_MATPLOTLIB = False
import numpy as np
import pandas as pd

DEFAULT_ROOT = Path("outputs/limits_study/d1_d8")


def _load_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _load_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.is_file() else None


def _save_fig(fig: plt.Figure, out_base: Path) -> list[str]:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    saved = []
    for ext in (".png", ".pdf"):
        p = out_base.with_suffix(ext)
        fig.savefig(p, dpi=300, bbox_inches="tight")
        saved.append(p.as_posix())
    plt.close(fig)
    return saved


def plot_fig2_d1_d2(root: Path, fig_dir: Path) -> list[str]:
    sv_df = _load_csv(root / "d1" / "d1_singular_values.csv")
    core_df = _load_csv(root / "d1" / "d1_core_spectrum.csv")
    scale_df = _load_csv(root / "d2" / "d2_scale_aware_table.csv")
    grid_df = _load_csv(root / "d2" / "d2_robustness_grid.csv")
    v1 = _load_json(root / "d1" / "d1_verdict.json")
    if sv_df is None or core_df is None or scale_df is None or grid_df is None:
        return []

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2))
    fig.suptitle("Figure 2 — Direction Collapse (D1) and Amplitude Collapse / Metric Blindness (D2)", fontsize=13, fontweight="bold")

    # Panel A: Cumulative SVD energy
    ax = axes[0, 0]
    palette = {
        "Measured": ("#1f77b4", "-", "o"),
        "cellina_mlp": ("#2ca02c", "-", "s"),
        "cellina_gat": ("#d62728", "-", "^"),
        "refspatialvae": ("#9467bd", "-", "D"),
        "linear_cis_shift": ("#ff7f0e", "--", "v"),
    }
    for m_name, (col, ls, mk) in palette.items():
        sub = sv_df[(sv_df["model"] == m_name) & (sv_df["arm"].isin(["observed", "hard_zero"]))]
        if sub.empty:
            continue
        pr_val = float(core_df[(core_df["model"] == m_name) & (core_df["arm"].isin(["observed", "hard_zero"]))]["effective_dim_pr"].iloc[0])
        ax.plot(sub["k"], sub["cum_energy"], label=f"{m_name} (PR={pr_val:.2f})", color=col, linestyle=ls, marker=mk, markersize=4, linewidth=1.8)
    ax.axhline(0.90, color="#666666", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Number of singular components k")
    ax.set_ylabel("Cumulative response energy share")
    ax.set_title("a. Singular value spectrum (17 x 25,556 Systema-centered)")
    ax.set_xlim(1, 16)
    ax.set_ylim(0, 1.03)
    ax.legend(fontsize=8, frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Mean pairwise cosine vs centering floor -1/16
    ax = axes[0, 1]
    show_models = ["Measured", "linear_cis_shift", "cellina_mlp", "spatialprop_raw", "spatialprop_tempered", "refspatialvae", "cellina_gat"]
    sub_c = core_df[(core_df["model"].isin(show_models)) & (core_df["arm"].isin(["observed", "hard_zero"]))].copy()
    sub_c["order"] = sub_c["model"].map({m: i for i, m in enumerate(show_models)})
    sub_c = sub_c.sort_values("order")
    y_pos = np.arange(len(sub_c))
    ax.axvline(-1.0 / 16.0, color="#d62728", linestyle="--", linewidth=1.2, label="Centering floor (-1/16 = -0.0625)")
    ax.axvline(0.0, color="#333333", linestyle=":", linewidth=1.0, label="No shared direction (0)")
    colors_b = ["#1f77b4" if m == "Measured" else "#7b3294" for m in sub_c["model"]]
    ax.hlines(y_pos, -1.0 / 16.0, sub_c["mean_pairwise_cosine"], color=colors_b, alpha=0.5, linewidth=2.0)
    ax.scatter(sub_c["mean_pairwise_cosine"], y_pos, color=colors_b, s=55, zorder=3)
    for y_i, val in zip(y_pos, sub_c["mean_pairwise_cosine"]):
        ax.text(val + 0.004, y_i, f"{val:+.3f}", va="center", fontsize=8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub_c["model"], fontsize=8.5)
    ax.set_xlabel("Mean pairwise cosine across 136 locus pairs")
    ax.set_title("b. Measured responses repel; collapsed models align")
    if v1 and "cross_half_signal_pr_band_95" in v1:
        band = v1["cross_half_signal_pr_band_95"]
        ax.text(
            0.02,
            0.04,
            f"Half-A PR 95% band: [{v1['half_a_pr_band_95'][0]:.1f}, {v1['half_a_pr_band_95'][2]:.1f}]\n"
            f"Debiased signal PR: {band[1]:.2f} [{band[0]:.2f}, {band[2]:.2f}]",
            transform=ax.transAxes,
            fontsize=7.5,
            bbox={"facecolor": "#f7f7f7", "alpha": 0.85, "edgecolor": "#cccccc"},
        )
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # Panel C: DE-weighted Spearman rho vs Variance Explained R^2 dumbbell
    ax = axes[1, 0]
    hz_sc = scale_df[scale_df["arm"] == "hard_zero"].copy()
    hz_sc = hz_sc.sort_values("de_weighted_primary_12", ascending=True)
    y_c = np.arange(len(hz_sc))
    ax.hlines(y_c, hz_sc["median_variance_explained"], hz_sc["de_weighted_primary_12"], color="#888888", linewidth=2.2)
    ax.scatter(hz_sc["median_variance_explained"], y_c, facecolors="white", edgecolors="#d62728", s=65, linewidths=1.8, label="Variance explained R²", zorder=4)
    ax.scatter(hz_sc["de_weighted_primary_12"], y_c, color="#5e3c99", s=65, label="Reported DE-weighted ρ", zorder=4)
    for yi, r2v, rhov in zip(y_c, hz_sc["median_variance_explained"], hz_sc["de_weighted_primary_12"]):
        ax.text(rhov + 0.012, yi, f"ρ={rhov:.2f} | R²={r2v*100:.1f}%", va="center", fontsize=7.8)
    ax.set_yticks(y_c)
    ax.set_yticklabels(hz_sc["model"], fontsize=8.5)
    ax.set_xlabel("Score (0 to 1 scale)")
    ax.set_xlim(-0.05, max(0.75, float(hz_sc["de_weighted_primary_12"].max()) + 0.22))
    ax.set_title("c. Same predictions scored two ways (metric blindness)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # Panel D: 20-cell detection x pseudocount robustness heatmap (max amplitude ratio across 3 core models)
    ax = axes[1, 1]
    g_core = grid_df[(grid_df["arm"] == "hard_zero") & (grid_df["model"].isin(["cellina_mlp", "cellina_gat", "refspatialvae"]))]
    piv = g_core.pivot_table(index="detection_threshold", columns="pseudocount_name", values="median_amplitude_ratio", aggfunc="max")
    col_order = [c for c in ["1e-6", "1e-3", "1e-2", "half_min_nonzero"] if c in piv.columns]
    piv = piv[col_order]
    im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=max(0.25, float(piv.to_numpy().max())))
    ax.set_xticks(np.arange(len(col_order)))
    ax.set_xticklabels(col_order, fontsize=8.5)
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels([f">= {int(round(t*100))}%" for t in piv.index], fontsize=8.5)
    for r_i in range(piv.shape[0]):
        for c_i in range(piv.shape[1]):
            val = float(piv.iloc[r_i, c_i])
            ax.text(c_i, r_i, f"{val:.3f}", ha="center", va="center", fontsize=8.5, color="black" if val < 0.18 else "white")
    ax.set_xlabel("Pseudocount")
    ax.set_ylabel("Clean-control gene detection filter")
    ax.set_title("d. 20-cell robustness grid (max median ||p||/||t|| of 3 core models)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_fig(fig, fig_dir / "fig2_d1_d2_direction_and_amplitude")


def plot_fig3_d3_d7(root: Path, fig_dir: Path) -> list[str]:
    cos_df = _load_csv(root / "d3" / "d3_pairwise_cosine.csv")
    axis_df = _load_csv(root / "d3" / "d3_v1_axis_alignment.csv")
    perm_df = _load_csv(root / "d7" / "d7_permutation_null_summary.csv")
    four_df = _load_csv(root / "d7" / "d7_four_way_rescoring.csv")
    draws_path = root / "d7" / "d7_permutation_null_draws.npz"
    if cos_df is None or perm_df is None or four_df is None:
        return []

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.4))
    fig.suptitle("Figure 3 — Shared-Bias Convergence (D3) and Metric Calibration / Null (D7)", fontsize=13, fontweight="bold")

    # Panel A: Pairwise cosine heatmap
    ax = axes[0, 0]
    sub_c = cos_df[(cos_df["arm"] == "hard_zero") & (cos_df["gene_scope"] == "all_expressed_25556")]
    order = [m for m in ["Measured", "cellina_mlp", "cellina_gat", "refspatialvae", "spatialprop_raw", "spatialprop_tempered", "linear_cis_shift"] if m in set(sub_c["model_a"])]
    piv = sub_c.pivot(index="model_a", columns="model_b", values="mean_per_locus_cosine").loc[order, order]
    im = ax.imshow(piv.to_numpy(), cmap="PuBu", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(order, rotation=32, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(order, fontsize=8)
    for i in range(len(order)):
        for j in range(len(order)):
            val = float(piv.iloc[i, j])
            txt = "—" if i == j else f"{val:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color="white" if val > 0.65 and i != j else "black")
    ax.set_title("a. Mean per-locus cosine (models align > model-data)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel B: Naming shared direction v1
    ax = axes[0, 1]
    if axis_df is not None:
        ax_sub = axis_df[axis_df["shared_vector"] == "frobenius_equalized_v1"].sort_values("abs_cosine", ascending=True)
        y_b = np.arange(len(ax_sub))
        ax.barh(y_b, ax_sub["abs_cosine"], color="#5e3c99", alpha=0.85)
        for yi, val in zip(y_b, ax_sub["abs_cosine"]):
            ax.text(val + 0.01, yi, f"{val:.3f}", va="center", fontsize=8)
        ax.set_yticks(y_b)
        ax.set_yticklabels(ax_sub["reference_axis"], fontsize=8)
        ax.set_xlim(0, min(1.05, float(ax_sub["abs_cosine"].max()) + 0.16))
        ax.set_xlabel("|cos(v1, named axis)|")
        ax.set_title("b. Identifying leading shared direction v1")
        ax.grid(axis="x", alpha=0.25)

    # Panel C: 10,000-permutation null distributions vs observed DE-weighted rho
    ax = axes[1, 0]
    p_sub = perm_df[
        (perm_df["cohort"] == "mouse2_GSM9659883")
        & (perm_df["arm"] == "hard_zero")
        & (perm_df["metric"] == "de_weighted_primary")
        & (perm_df["locus_scope"] == "primary_12")
    ].copy()
    if draws_path.is_file():
        z = np.load(draws_path, allow_pickle=False)
        show_m = [m for m in ["linear_cis_shift", "cellina_gat", "cellina_mlp", "refspatialvae", "spatialprop_tempered"] if f"m2__{m}__hard_zero" in z.files]
        y_p = np.arange(len(show_m))
        for yi, m in enumerate(show_m):
            dr = z[f"m2__{m}__hard_zero"]
            q05, q50, q95 = np.quantile(dr, [0.05, 0.50, 0.95])
            obs = float(p_sub[p_sub["model"] == m]["observed"].iloc[0])
            pval = float(p_sub[p_sub["model"] == m]["empirical_p_one_sided"].iloc[0])
            ax.plot([q05, q95], [yi, yi], color="#999999", linewidth=5.0, solid_capstyle="round", label="Perm null 5-95%" if yi == 0 else None)
            ax.scatter([q50], [yi], color="#444444", s=30, zorder=3)
            ax.scatter([q95], [yi], color="#d62728", marker="|", s=140, linewidths=2.0, label="Perm 95th pct" if yi == 0 else None, zorder=4)
            ax.scatter([obs], [yi], color="#1f77b4", s=70, label="Observed ρ" if yi == 0 else None, zorder=5)
            # Keep annotations short enough to stay inside this panel. The
            # permutation p-values remain in d7_permutation_null_summary.csv.
            ax.text(max(obs, q95) + 0.018, yi, f"obs {obs:.2f} / q95 {q95:.2f}", va="center", fontsize=7.2)
        ax.set_yticks(y_p)
        ax.set_yticklabels(show_m, fontsize=8.5)
        ax.set_xlabel("Mouse 2 DE-weighted Spearman ρ (12 primary loci)")
        ax.set_title("c. 10,000-permutation null (gray 5–95%, red q95) vs observed (blue)")
        ax.set_xlim(min(-0.15, float(p_sub["perm_q50"].min()) - 0.15), max(0.75, float(p_sub["observed"].max()) + 0.30))
        ax.grid(axis="x", alpha=0.25)

    # Panel D: Four-way rescoring comparison
    ax = axes[1, 1]
    f_sub = four_df[four_df["model"] != "concert"].copy()
    metrics = [
        ("metric1_de_weighted_primary12", "M1: DE-wtd ρ"),
        ("metric2_all_gene_spearman17", "M2: All-gene ρ"),
        ("metric3_half_a_indep_panel_primary12", "M3: Half-A panel"),
        ("metric4_pearson_lfc_expressed17", "M4: Pearson LFC"),
    ]
    x = np.arange(len(f_sub))
    width = 0.19
    cols_m = ["#5e3c99", "#1f77b4", "#2ca02c", "#e66101"]
    for idx_m, ((col, lbl), color) in enumerate(zip(metrics, cols_m)):
        ax.bar(x + (idx_m - 1.5) * width, f_sub[col], width=width, label=lbl, color=color, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(f_sub["model"], rotation=25, ha="right", fontsize=8)
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_ylabel("Score")
    ax.set_title("d. Four-way metric rescoring (rank stability check)")
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_fig(fig, fig_dir / "fig3_d3_d7_shared_bias_and_null")


def plot_fig4_d8_d4(root: Path, fig_dir: Path) -> list[str]:
    d8_sum = _load_csv(root / "d8" / "d8_sweep_summary.csv")
    d8_int = _load_csv(root / "d8" / "d8_interventional_summary.csv")
    d8_v = _load_json(root / "d8" / "d8_verdict.json")
    d8_sp = _load_csv(root / "d8" / "d8_spillover_d4_bridge.csv")
    d4_w = _load_csv(root / "d4" / "d4_paired_wilcoxon.csv")
    d4_pc = _load_csv(root / "d4" / "d4_positive_control.csv")
    d4_ring = _load_csv(root / "d4" / "d4_multiring_gain_decay.csv")
    if d4_w is None and d8_sum is None:
        return []

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2))
    fig.suptitle("Figure 4 — Latent-Niche Non-Identifiability (D8) and Oracle Channel / Spillover (D4)", fontsize=13, fontweight="bold")

    # Panel A: D8 niche-to-causal sweep (normalized 0-1 curves like Figure 8b)
    ax = axes[0, 0]
    if d8_sum is not None and not d8_sum.empty:
        g = d8_sum["gamma_niche_to_causal"].to_numpy()
        ax.plot(g, d8_sum["gnn_pr_mean"] / d8_sum["truth_pr_mean"].clip(lower=1e-6), "o-", color="#1f77b4", linewidth=2.0, label="D1: GNN PR / Truth PR")
        ax.plot(g, d8_sum["gnn_amp_ratio_mean"], "s-", color="#e66101", linewidth=2.0, label="D2: GNN amplitude ratio")
        ax.plot(g, d8_sum["cos_mlp_gnn_mean"], "^-", color="#5e3c99", linewidth=2.0, label="D3: cos(SimMLP, SimGNN)")
        ax.plot(g, d8_sum["cos_gnn_truth_mean"], "v--", color="#666666", linewidth=1.5, label="cos(SimGNN_obs, Truth)")
        if d8_int is not None and not d8_int.empty:
            sub_int = d8_int[(d8_int["arm"] == "hard_zero") & (d8_int["model"] == "SimGNN_interv")].sort_values("gamma_niche_to_causal")
            if not sub_int.empty:
                ax.plot(
                    sub_int["gamma_niche_to_causal"].to_numpy(),
                    sub_int["cos_truth"].to_numpy(),
                    "D-.",
                    color="#2ca02c",
                    linewidth=1.8,
                    markersize=4.5,
                    label="Simulator positive control: cos(SimGNN_interv, Truth)",
                )
        if d8_v and "best_estimated_real_gamma" in d8_v:
            bg = float(d8_v["best_estimated_real_gamma"])
            ax.axvline(bg, color="#d62728", linestyle=":", linewidth=1.6, label=f"Best real-data match (γ={bg:.2f})")
        ax.set_xscale("log")
        ax.set_xlabel("Niche-to-causal strength ratio γ = ||B|| / ||A||")
        ax.set_ylabel("Normalized metric value")
        ax.set_title("a. D8 synthetic 2D tissue sweep (MLP & GNN)")
        ax.legend(fontsize=7.5)
        ax.grid(alpha=0.25)
    else:
        ax.text(0.5, 0.5, "D8 simulation sweep pending ORCD GPU run", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("a. D8 synthetic 2D tissue sweep (pending)")

    # Panel B: D4 paired (intracellular - secretome) 95% CIs + Positive Control
    ax = axes[0, 1]
    if d4_w is not None:
        sub_w = d4_w[(d4_w["cohort"] == "mouse2_GSM9659883") & (d4_w["metric"] == "de_weighted_primary") & (d4_w["locus_scope"] == "all_17")].copy()
        labels = list(sub_w["model"])
        means = list(sub_w["diff_intra_minus_sec_mean"])
        lo_err = [m - lo for m, lo in zip(means, sub_w["diff_raw_ci95_lo"])]
        hi_err = [hi - m for m, hi in zip(means, sub_w["diff_raw_ci95_hi"])]
        colors_p = ["#5e3c99"] * len(labels)
        if d4_pc is not None:
            pc_row = d4_pc[(d4_pc["snr_regime"] == "matched_snr") & (d4_pc["arm"] == "CONTRAST_secretome_minus_intracellular")]
            if not pc_row.empty:
                # Flip sign to (intracellular - secretome) for apples-to-apples axis!
                m_pc = -float(pc_row["mean_de_top200_rho"].iloc[0])
                lo_pc = -float(pc_row["ci95_hi"].iloc[0])
                hi_pc = -float(pc_row["ci95_lo"].iloc[0])
                labels.append("POSITIVE CONTROL\n(LR-only truth)")
                means.append(m_pc)
                lo_err.append(m_pc - lo_pc)
                hi_err.append(hi_pc - m_pc)
                colors_p.append("#2ca02c")
        y_w = np.arange(len(labels))
        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.1)
        for yi, m, le, he, c in zip(y_w, means, lo_err, hi_err, colors_p):
            ax.errorbar(m, yi, xerr=[[max(le, 0.0)], [max(he, 0.0)]], fmt="o", color=c, capsize=4, markersize=7, linewidth=1.8)
        ax.set_yticks(y_w)
        ax.set_yticklabels(labels, fontsize=8.2)
        ax.set_xlabel("Paired Δρ = oracle_intracellular − oracle_secretome (95% CI)")
        ax.set_title("b. D4 intracellular vs secretome (+ LR positive control)")
        ax.grid(axis="x", alpha=0.25)

    # Panel C: D4 Multi-ring Distance Test (Figure 6) — Unmodified Mode B vs Leak-Free vs Mode A
    ax = axes[1, 0]
    if d4_ring is not None and not d4_ring.empty:
        pref = "modeB_ring_receiver_forward_fp32" if (d4_ring["eval_mode"] == "modeB_ring_receiver_forward_fp32").any() else "modeA_fixed_pred_vs_ring_truth"
        sub_r = d4_ring[d4_ring["eval_mode"] == pref]
        x_r = [1, 2, 3]
        for _, row in sub_r.iterrows():
            ax.plot(x_r, [row["ring1_oracle_gain"], row["ring2_oracle_gain"], row["ring3_oracle_gain"]], "o-", linewidth=1.6, label=row["model"])
        if "additive_ring1_oracle_gain" in sub_r.columns and sub_r["additive_ring1_oracle_gain"].notna().any():
            med_add = [
                float(sub_r["additive_ring1_oracle_gain"].median()),
                float(sub_r["additive_ring2_oracle_gain"].median()),
                float(sub_r["additive_ring3_oracle_gain"].median()),
            ]
            ax.plot(x_r, med_add, "s--", color="#111111", linewidth=2.2, label="Leak-free direct additive (median)")
        ax.axhline(0, color="#333333", linestyle=":", linewidth=0.9)
        ax.set_xticks(x_r)
        ax.set_xticklabels(["Ring 1\n(1-15 NN)", "Ring 2\n(16-30 NN)", "Ring 3\n(31-45 NN)"])
        ax.set_ylabel("Oracle gain Δρ (oracle_full − hard_zero)")
        ax.set_title(f"c. D4 multi-ring distance decay ({'Mode B GPU' if 'modeB' in pref else 'Mode A CPU'})")
        ax.legend(fontsize=7.2)
        ax.grid(alpha=0.25)
    else:
        ax.text(0.5, 0.5, "D4 multi-ring test pending ORCD GPU run", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("c. D4 multi-ring distance decay (pending)")

    # Panel D: D8 spillover bridge (raw Ring-1 Spearman rho: secretome vs intracellular across delta)
    ax = axes[1, 1]
    if d8_sp is not None and not d8_sp.empty:
        sub_s = d8_sp[(d8_sp["ring_band"] == "ring1") & (d8_sp["model"] == "SimGNN")].groupby("delta_spillover", as_index=False)[
            ["hard_zero_rho", "oracle_full_rho", "oracle_secretome_rho", "oracle_intracellular_rho"]
        ].mean()
        ax.plot(sub_s["delta_spillover"], sub_s["oracle_full_rho"], "o-", color="#1f77b4", linewidth=2.0, label="Oracle full ρ")
        ax.plot(sub_s["delta_spillover"], sub_s["oracle_secretome_rho"], "s-", color="#2ca02c", linewidth=2.0, label="Oracle secretome ρ")
        ax.plot(sub_s["delta_spillover"], sub_s["oracle_intracellular_rho"], "^-", color="#d62728", linewidth=2.0, label="Oracle intracellular ρ")
        ax.plot(sub_s["delta_spillover"], sub_s["hard_zero_rho"], "k--", linewidth=1.3, alpha=0.75, label="Hard-zero baseline ρ")
        ax.set_xlabel("Segmentation spillover parameter δ")
        ax.set_ylabel("Ring-1 Spearman ρ vs true Δx (SimGNN)")
        ax.set_title("d. D8 spillover sensitivity: secretome >> intracellular across δ")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    else:
        ax.text(0.5, 0.5, "D8 spillover bridge pending ORCD GPU run", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("d. D8+D4 spillover bridge (pending)")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_fig(fig, fig_dir / "fig4_d8_d4_mechanism_and_identifiability")


def plot_figS_d5_d6(root: Path, fig_dir: Path) -> list[str]:
    d5_cmp = _load_csv(root / "d5" / "d5_model_vs_smoother.csv")
    d6_p = _load_csv(root / "d6" / "d6_paired_checkpoints.csv")
    if d5_cmp is None and d6_p is None:
        return []

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    fig.suptitle("Supplementary Controls — Smoother Equivalence (D5) and Reconstruction-Intervention Gap (D6)", fontsize=12, fontweight="bold")

    ax = axes[0]
    if d5_cmp is not None:
        sub = d5_cmp[(d5_cmp["arm"] == "hard_zero") & (d5_cmp["smoother"] == "S2_spread_cis_oracle")].copy()
        y_i = np.arange(len(sub))
        ax.barh(y_i - 0.17, sub["mean_cosine_model_vs_smoother"], height=0.32, color="#7b3294", label="cos(model, S2 smoother)")
        ax.barh(y_i + 0.17, sub["partial_pearson_given_smoother"], height=0.32, color="#008837", label="Partial r(model, truth | S2)")
        ax.axvline(0.0, color="#333333", linewidth=0.8)
        ax.set_yticks(y_i)
        ax.set_yticklabels(sub["model"], fontsize=8.5)
        ax.set_xlabel("Correlation / Cosine")
        ax.set_title("a. D5 alignment with S2 smoother & incremental value")
        ax.legend(fontsize=8)
        ax.grid(axis="x", alpha=0.25)

    ax = axes[1]
    if d6_p is not None:
        sub6 = d6_p[d6_p["is_unique_checkpoint"]]
        markers = {"cellina_mlp": "o", "cellina_gat": "^", "refspatialvae": "D", "spatialprop_raw": "s"}
        for m, grp in sub6.groupby("model"):
            ax.scatter(grp["val_recon_pearson"], grp["hard_zero_mean_cosine"], s=70, marker=markers.get(m, "o"), label=m)
        ax.plot([0, 1], [0, 1], "--", color="#999999", linewidth=1.0, label="1:1 line")
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(-0.05, 1.02)
        ax.set_xlabel("Validation reconstruction Pearson (selection criterion)")
        ax.set_ylabel("Hard-zero mean per-locus cosine (target)")
        ax.set_title(f"b. D6 selection gap across n={len(sub6)} retained checkpoints")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig(fig, fig_dir / "figS_d5_d6_controls")


def summarize(root: Path = DEFAULT_ROOT) -> dict:
    verdicts: dict[str, dict] = {}
    for d in ("d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8"):
        v = _load_json(root / d / f"{d}_verdict.json")
        verdicts[d.upper()] = v if v is not None else {"diagnostic": d.upper(), "verdict": "PENDING"}

    # Auto-sync D4 ring attribution from d4_multiring_gain_decay.csv if freshly fetched from ORCD
    d4_ring_df = _load_csv(root / "d4" / "d4_multiring_gain_decay.csv")
    if d4_ring_df is not None and not d4_ring_df.empty and verdicts["D4"].get("verdict") != "PENDING":
        mode_a = d4_ring_df[d4_ring_df["eval_mode"] == "modeA_fixed_pred_vs_ring_truth"]
        mode_b = d4_ring_df[d4_ring_df["eval_mode"] == "modeB_ring_receiver_forward_fp32"]
        med_mode_a = float(mode_a["ring2_over_ring1_ratio"].median()) if not mode_a.empty else float("nan")
        med_mode_b = float(mode_b["ring2_over_ring1_ratio"].median()) if not mode_b.empty else float("nan")
        # Attribute with fresh receiver-forward predictions when available. Mode A
        # scores fixed predictions against changing ring truths and is reported as
        # a distinct comparison, not silently substituted for the Mode B gate.
        selected_mode = "modeB_ring_receiver_forward_fp32" if np.isfinite(med_mode_b) else "modeA_fixed_pred_vs_ring_truth"
        med_selected = med_mode_b if np.isfinite(med_mode_b) else med_mode_a
        sel_df = mode_b if not mode_b.empty else mode_a
        med_add_r1 = float(sel_df["additive_ring1_oracle_gain"].median()) if "additive_ring1_oracle_gain" in sel_df.columns else float("nan")
        med_add_r2 = float(sel_df["additive_ring2_oracle_gain"].median()) if "additive_ring2_oracle_gain" in sel_df.columns else float("nan")
        if np.isfinite(med_selected):
            if np.isfinite(med_mode_b) and med_mode_b >= 0.75 and np.isfinite(med_add_r2) and abs(med_add_r2) < 0.03:
                attr = "SHARED_CONTROL_DENOMINATOR_LEAK"
            else:
                attr = (
                    "SEGMENTATION_SPILLOVER"
                    if med_selected < 0.50
                    else ("SHARED_NICHE_CONFOUNDING" if med_selected >= 0.75 else "MIXED_SPILLOVER_AND_SHARED_NICHE")
                )
            verdicts["D4"]["ring_attribution"] = attr
            verdicts["D4"]["ring_attribution_eval_mode"] = selected_mode
            verdicts["D4"]["ring2_over_ring1_gain_ratio_median"] = med_selected
            if np.isfinite(med_mode_a):
                verdicts["D4"]["modeA_ring2_over_ring1_gain_ratio_median"] = med_mode_a
            if np.isfinite(med_mode_b):
                verdicts["D4"]["modeB_ring2_over_ring1_gain_ratio_median"] = med_mode_b
            if np.isfinite(med_add_r1) and np.isfinite(med_add_r2):
                verdicts["D4"]["leak_free_additive_ring1_gain_median"] = med_add_r1
                verdicts["D4"]["leak_free_additive_ring2_gain_median"] = med_add_r2
            if np.isfinite(med_mode_a) and np.isfinite(med_mode_b):
                extra_leak = (
                    f" Under leak-free direct additive delta, Mode B gain collapses to R1={med_add_r1:+.4f}, R2={med_add_r2:+.4f}."
                    if np.isfinite(med_add_r2)
                    else ""
                )
                verdicts["D4"]["ring_attribution_note"] = (
                    f"Median Ring 2/Ring 1 gain ratio is {med_mode_a:.3f} in Mode A (fixed predictions scored against each ring's truth) "
                    f"and {med_mode_b:.3f} in Mode B (fresh strict-FP32 receiver-forward passes).{extra_leak}"
                )
            if str(verdicts["D4"].get("verdict", "")).startswith("CONFIRMED"):
                verdicts["D4"]["verdict"] = f"CONFIRMED_ATTRIBUTED_{attr}"
            (root / "d4" / "d4_verdict.json").write_text(json.dumps(verdicts["D4"], indent=2) + "\n", encoding="utf-8")

    # Evaluate the explicit Day-2 Project-Kill Decision Point from page 24:
    # "The one combination that ends the project: D1 killed AND D7 awkward."
    d1_lit = verdicts["D1"].get("literal_pdf_verdict", verdicts["D1"].get("verdict", "PENDING"))
    d1_deb = verdicts["D1"].get("debiased_signal_verdict", "PENDING")
    d7_v = verdicts["D7"].get("verdict", "PENDING")
    d1_killed_literal = "KILLED" in str(d1_lit)
    d1_killed_debiased = "KILLED" in str(d1_deb)
    d7_awkward = str(d7_v) == "AWKWARD_CASE"
    kill_combo_literal = bool(d1_killed_literal and d7_awkward)
    kill_combo_debiased = bool(d1_killed_debiased and d7_awkward)

    fig_dir = root / "figures"
    figs = []
    if HAS_MATPLOTLIB:
        figs.extend(plot_fig2_d1_d2(root, fig_dir))
        figs.extend(plot_fig3_d3_d7(root, fig_dir))
        figs.extend(plot_fig4_d8_d4(root, fig_dir))
        figs.extend(plot_figS_d5_d6(root, fig_dir))

    board = {
        "day2_decision_point": {
            "d1_literal_verdict": d1_lit,
            "d1_debiased_signal_verdict": d1_deb,
            "d7_verdict": d7_v,
            "kill_combination_triggered_literal": kill_combo_literal,
            "kill_combination_triggered_debiased": kill_combo_debiased,
        },
        "verdicts": verdicts,
        "figures_created": figs,
    }
    (root / "verdict_board.json").write_text(json.dumps(board, indent=2) + "\n", encoding="utf-8")

    # Render concise, complete markdown report
    lines = [
        "# D1–D8 Pre-Registered Diagnostic Verdict Board & Summary",
        "",
        "## Four Connected Paper Findings",
        "1. **Scoring Formula Leakage (`D7b`, `D4`, 6-Fold Cross-Tissue Audit):** The standard `1e-6` LFC Spearman metric leaks shared `control == 0` sparsity (`15.2%` in Hippocampus Mouse 2, `40.5%` 3-fold Hippo mean, `27.0%` 3-fold SPAC-seq mean), allowing a zero-biology `+0.001` constant dummy to beat every model in **both** tissues and accounting for >95% of Mode B's apparent multi-ring oracle gain (`1.003` -> `+0.0123 / +0.0044`).",
        "2. **Weak Reproducible Tissue Signal (`D1`, `D4` Observed, Mouse-to-Mouse Ceiling):** Cross-half debiasing reduces apparent Hippocampus dimensionality from raw `PR = 14.32` down to `PR = 1.09` alongside near-zero Ring-1 VST split-half cosine (`+0.0021`), and direct mouse-to-mouse biological reproducibility across animals (`3` pairs/tissue) is near zero under zero-leak scoring (`+0.0064` Hippo `direct_additive` ρ; `+0.0116` SPAC); SPAC-seq near/far distance effects remain **non-estimable** (`0/9` folds with eligible near/far centers).",
        "3. **Observational Models Capture Shared Tissue Patterns (`D2`, `D3`, `D5`, `D6`):** Across `n = 3` mice per tissue (6 folds total), independent observational architectures (`Cellina GAT`, `Cellina MLP`, `RefSpatialVAE`) resemble one another more closely than measured responses (`unmodified_lfc` `hard_zero` `cos = 0.531` vs `0.173` in Hippo; `0.482` vs `0.180` in SPAC), while direct-change alignment is weak in absolute terms (`cos = 0.071` vs `-0.007` Hippo; `0.179` vs `-0.013` SPAC) and accompanied by `22x–163x` amplitude collapse (`D2`). Because each tissue has 3 mice, these cross-tissue patterns provide supportive rather than large-scale replication evidence.",
        "4. **Identifiability Mechanism & Simulator Positive Control (`D8`):** Latent niche confounding (`gamma = ||B||/||A|| = 2.50`) reproduces D1–D3 in a constant-variance 2D simulator; evaluated on independent held-out simulation seeds, perturbation-paired training (`SimGNN_interv`) avoids niche-driven dimensionality collapse (`PR = 13.7` vs `2.9`) and improves recovery at moderate confounding (`gamma = 2.50–4.00`) before weakening near the measurement-noise floor (`gamma >= 6.5`). Because this tests only the simulated system, whether intervention-trained models succeed in real tissue remains an open question.",
        "",
        "## Day-2 Decision Point Check",
        f"- **D1 (Literal Half-A Noise Band)**: `{d1_lit}`",
        f"- **D1 (Noise-Corrected Cross-Half Signal PR)**: `{d1_deb}`",
        f"- **D7 (10,000-Permutation Null + 4-Way Rescoring)**: `{d7_v}`",
        f"- **Project-Kill Combination (`D1 killed AND D7 awkward`)**: literal=`{kill_combo_literal}`, debiased=`{kill_combo_debiased}`",
        "",
        "## Pre-Registered Status Board (D1–D8)",
        "",
        "| ID | Status / Verdict | Key Finding |",
        "|---|---|---|",
    ]
    for k in ("D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8"):
        vd = verdicts[k]
        status = vd.get("verdict", vd.get("literal_pdf_verdict", "PENDING"))
        note = str(vd.get("note", "Pending run.")).replace("\n", " ")
        lines.append(f"| **{k}** | `{status}` | {note} |")

    # Append compact numeric tables where available
    d2_sc = _load_csv(root / "d2" / "d2_scale_aware_table.csv")
    if d2_sc is not None:
        lines.extend(["", "## D2 Scale-Aware Metrics Beside Spearman ρ (Mouse 2, `hard_zero`)", ""])
        hz = d2_sc[d2_sc["arm"].isin(["hard_zero", "structural_null"])]
        lines.append("| Model | Amp Ratio | Fold Small | Rel Err | R² (%) | α* | Rescaled Rel Err | DE-wtd ρ (12) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in hz.iterrows():
            lines.append(
                f"| {r['model']} | {r['median_amplitude_ratio']:.4f} | {r['median_fold_too_small']:.1f}x | "
                f"{r['median_relative_error']:.3f} | {r['median_variance_explained']*100:.2f}% | "
                f"{r['median_alpha_star']:.1f}x | {r['median_rescaled_relative_error']:.3f} | {r['de_weighted_primary_12']:.3f} |"
            )

    d7_p = _load_csv(root / "d7" / "d7_permutation_null_summary.csv")
    if d7_p is not None:
        sub7 = d7_p[
            (d7_p["cohort"] == "mouse2_GSM9659883")
            & (d7_p["metric"] == "de_weighted_primary")
            & (d7_p["locus_scope"] == "primary_12")
        ]
        lines.extend(["", "## D7 10,000-Permutation Locus-Label Null (Mouse 2, 12 Primary Loci, DE-weighted ρ)", ""])
        lines.append("| Model | Arm | Observed ρ | Perm Mean | Perm 95th | Perm 99th | Emp p | Beats q95 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|:---:|")
        for _, r in sub7.iterrows():
            lines.append(
                f"| {r['model']} | {r['arm']} | {r['observed']:.3f} | {r['perm_mean']:.3f} | "
                f"{r['perm_q95']:.3f} | {r['perm_q99']:.3f} | {r['empirical_p_one_sided']:.4f} | {bool(r['beats_q95'])} |"
            )

    d7_4 = _load_csv(root / "d7" / "d7_four_way_rescoring.csv")
    if d7_4 is not None:
        lines.extend(["", "## D7 Four-Way Metric Rescoring (Mouse 2, `hard_zero`)", ""])
        lines.append("| Model | M1 DE-wtd ρ (rank) | M2 All-gene ρ (rank) | M3 Half-A panel (rank) | M4 Pearson LFC (rank) |")
        lines.append("|---|---:|---:|---:|---:|")
        for _, r in d7_4.iterrows():
            def _fmt(v, rk):
                return f"{v:.3f} (#{int(rk)})" if pd.notna(rk) else f"{v:.3f}"
            lines.append(
                f"| {r['model']} | {_fmt(r['metric1_de_weighted_primary12'], r['rank_m1_de_weighted'])} | "
                f"{_fmt(r['metric2_all_gene_spearman17'], r['rank_m2_all_gene_spearman'])} | "
                f"{_fmt(r['metric3_half_a_indep_panel_primary12'], r['rank_m3_half_a_panel'])} | "
                f"{_fmt(r['metric4_pearson_lfc_expressed17'], r['rank_m4_pearson_lfc'])} |"
            )

    d7_leak = _load_csv(root / "d7" / "d7_denominator_leak_audit.csv")
    if d7_leak is not None:
        lines.extend(["", "## D7b Shared-Control Denominator-Leak Audit (`log2((max(ctrl + Δ, 0) + 1e-6)/(ctrl + 1e-6))`)", ""])
        lines.append("| Zero-Biology Dummy | Unmodified DE-wtd ρ (12) | Unmodified OOM DE ρ (12) | Unmodified All-gene ρ (17) | Unmodified Cosine | Direct-Additive Max Abs |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for _, r in d7_leak.iterrows():
            da = f"{r['direct_additive_max_abs_after_systema']:.2e}" if pd.notna(r["direct_additive_max_abs_after_systema"]) else "—"
            lines.append(
                f"| {r['dummy_control']} | {r['unmodified_de_weighted_primary12']:+.4f} | "
                f"{r['unmodified_out_of_mouse_de_rho12']:+.4f} | {r['unmodified_all_gene_systema_rho17']:+.4f} | "
                f"{r['unmodified_mean_cosine_to_truth']:+.4f} | {da} |"
            )

    d7_lf = _load_csv(root / "d7" / "d7_leak_free_permutation_null.csv")
    if d7_lf is not None:
        sub_lf = d7_lf[d7_lf["scoring_mode"] == "direct_additive_delta_expr"]
        lines.extend(["", "## D7b Strictly Zero-Leak Direct Additive Delta (10,000-Perm Null, 25,556 Expressed)", ""])
        lines.append("| Model | Arm | Effective Dim PR | Cosine to Truth | Observed ρ | Perm 95th | Emp p | Beats q95 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|:---:|")
        for _, r in sub_lf.iterrows():
            lines.append(
                f"| {r['model']} | {r['arm']} | {r['effective_dim_pr']:.2f} | {r['mean_cosine_to_truth']:+.4f} | "
                f"{r['observed']:+.4f} | {r['perm_q95']:+.4f} | {r['empirical_p_one_sided']:.4f} | {bool(r['beats_q95'])} |"
            )

    d4_r = _load_csv(root / "d4" / "d4_multiring_gain_decay.csv")
    if d4_r is not None and not d4_r.empty:
        lines.extend(["", "## D4 Multi-Ring Distance Decay (Ring 1: 1–15, Ring 2: 16–30, Ring 3: 31–45)", ""])
        mode_a = d4_r[d4_r["eval_mode"] == "modeA_fixed_pred_vs_ring_truth"]
        mode_b = d4_r[d4_r["eval_mode"] == "modeB_ring_receiver_forward_fp32"]
        if not mode_a.empty and not mode_b.empty:
            add_note = ""
            if "additive_ring1_oracle_gain" in mode_b.columns and mode_b["additive_ring1_oracle_gain"].notna().any():
                add_note = (
                    f" Under strictly zero-leak direct additive delta, Mode B gain collapses to "
                    f"R1 = {mode_b['additive_ring1_oracle_gain'].median():+.4f}, "
                    f"R2 = {mode_b['additive_ring2_oracle_gain'].median():+.4f}, "
                    f"R3 = {mode_b['additive_ring3_oracle_gain'].median():+.4f} "
                    f"(attribution: `{verdicts['D4'].get('ring_attribution', 'PENDING')}`)."
                )
            lines.append(
                f"Median Ring 2/Ring 1 gain ratio: Mode A fixed-prediction scoring = "
                f"{mode_a['ring2_over_ring1_ratio'].median():.3f}; Mode B fresh strict-FP32 receiver-forward = "
                f"{mode_b['ring2_over_ring1_ratio'].median():.3f}.{add_note}"
            )
            lines.append("")
        if "additive_ring1_oracle_gain" in d4_r.columns:
            lines.append("| Eval Mode | Model | Ring 1 Gain | Ring 2 Gain | Ring 3 Gain | R2/R1 Ratio | Leak-Free Add R1 | Leak-Free Add R2 | Leak-Free Add R3 |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
            for _, r in d4_r.iterrows():
                lines.append(
                    f"| {r['eval_mode']} | {r['model']} | {r['ring1_oracle_gain']:.3f} | "
                    f"{r['ring2_oracle_gain']:.3f} | {r['ring3_oracle_gain']:.3f} | {r['ring2_over_ring1_ratio']:.3f} | "
                    f"{r.get('additive_ring1_oracle_gain', float('nan')):+.4f} | {r.get('additive_ring2_oracle_gain', float('nan')):+.4f} | {r.get('additive_ring3_oracle_gain', float('nan')):+.4f} |"
                )
        else:
            lines.append("| Eval Mode | Model | Ring 1 Gain | Ring 2 Gain | Ring 3 Gain | R2/R1 Ratio |")
            lines.append("|---|---|---:|---:|---:|---:|")
            for _, r in d4_r.iterrows():
                lines.append(
                    f"| {r['eval_mode']} | {r['model']} | {r['ring1_oracle_gain']:.3f} | "
                    f"{r['ring2_oracle_gain']:.3f} | {r['ring3_oracle_gain']:.3f} | {r['ring2_over_ring1_ratio']:.3f} |"
                )

    zm_df = _load_csv(root / "per_mouse_zero_control_audit.csv")
    if zm_df is not None and not zm_df.empty:
        lines.extend(["", "## Per-Mouse Zero-Control & SpatialProp Scale Reconciliation (Uniform Definition)", ""])
        lines.append(
            "Using the exact `D7b` definition (`control_linear[targets][:, expressed] == 0.0`), the `15.2%` (`D7b`) and `40.5%` (3-fold Hippo) figures differ solely because "
            "Mouse 2 (`GSM9659883`, `15.24%`) is less sparse than `GSM8449354` (`49.27%`) and `GSM9659884` (`56.91%`). "
            "Likewise, `spatialprop_tempered` (`oracle_full`) exhibits extreme linear-scale overshoot (`max_abs_delta` up to `6,724`, `R² = -14,323%`) in the sparser mice, explaining its `3-fold mean R² = -6,561%` despite positive log-ratio Spearman (`+0.329`)."
        )
        lines.append("")
        lines.append("| Tissue | Mouse | Targets | Expressed Genes | Zero-Ctrl (Expr) | Zero-Ctrl (All) | SpatialProp Tempered Max |Δ| | SpatialProp Tempered R² |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for _, r in zm_df.iterrows():
            maxd = f"{r['sp_tempered_oracle_max_abs_delta']:,.1f}" if pd.notna(r["sp_tempered_oracle_max_abs_delta"]) else "—"
            spr2 = f"{r['sp_tempered_oracle_r2']*100:+,.1f}%" if pd.notna(r["sp_tempered_oracle_r2"]) else "—"
            lines.append(
                f"| {r['tissue']} | {r['fold']} | {int(r['n_targets'])} | {int(r['n_expressed_genes'])} | "
                f"{r['zero_ctrl_frac_expressed']*100:.2f}% | {r['zero_ctrl_frac_all_genes']*100:.2f}% | {maxd} | {spr2} |"
            )

    repro_df = _load_csv(root / "mouse_to_mouse_reproducibility.csv")
    repro_sum = _load_csv(root / "mouse_to_mouse_reproducibility_summary.csv")
    if repro_df is not None and not repro_df.empty:
        lines.extend(["", "## Direct Mouse-to-Mouse Biological Reproducibility (Observed Responses Across Animals)", ""])
        lines.append(
            "Pairwise agreement between measured held-out animal responses on shared target knockouts (`17` shared loci in Hippocampus across 3 mouse pairs; "
            "`41` shared loci in SPAC-seq across 3 mouse pairs) and shared expressed genes. Under zero-leak `direct_additive` and `shifted_log1p_vst` comparisons, "
            "cross-animal biological reproducibility is near zero in both tissues—establishing a tight empirical data ceiling on how much out-of-mouse prediction is recoverable."
        )
        lines.append("")
        lines.append("| Tissue | Pair | Scoring Mode | Shared Loci | Shared Expr | All-Gene ρ | Top-200 |ΔA| ρ | Mean Cos | 1st Angle (°) |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
        for _, r in repro_df.iterrows():
            lines.append(
                f"| {r['tissue']} | {r['mouse_a']}–{r['mouse_b']} | {r['scoring_mode']} | {int(r['n_shared_targets'])} | {int(r['n_shared_expressed'])} | "
                f"{r['all_gene_spearman_median']:+.4f} | {r['top200_abs_a_spearman_median']:+.4f} | "
                f"{r['mean_cosine']:+.4f} | {r['first_principal_angle_deg']:.2f} |"
            )
        if repro_sum is not None and not repro_sum.empty:
            lines.append("")
            lines.append("| Tissue (3-Pair Mean) | Scoring Mode | All-Gene ρ | Top-200 |ΔA| ρ | Mean Cos | 1st Angle (°) |")
            lines.append("|---|---|---:|---:|---:|---:|")
            for _, r in repro_sum.iterrows():
                lines.append(
                    f"| {r['tissue']} | {r['scoring_mode']} | {r['all_gene_spearman_median']:+.4f} | "
                    f"{r['top200_abs_a_spearman_median']:+.4f} | {r['mean_cosine']:+.4f} | {r['first_principal_angle_deg']:.2f} |"
                )

    d3_ct = _load_csv(root / "cross_tissue_d3_summary.csv")
    if d3_ct is not None and not d3_ct.empty:
        lines.extend(["", "## 6-Fold Cross-Tissue D3 Convergence (Supportive Evidence, n=3 Mice/Tissue)", ""])
        lines.append(
            "Because each tissue has only 3 mice and direct-change similarities are small in absolute terms, these 6-fold D3 metrics are supportive rather than a large-scale replication study."
        )
        lines.append("")
        lines.append("| Tissue | Arm | Scoring Mode | Model–Model Cos | Model–Truth Cos | Gap | Mean 1st Angle (°) | GAT–VAE Cos | GAT–VAE Angle (°) |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
        for _, r in d3_ct.iterrows():
            lines.append(
                f"| {r['tissue']} | {r['arm']} | {r['scoring_mode']} | {r['mean_model_model_cosine']:+.4f} | "
                f"{r['mean_model_truth_cosine']:+.4f} | {r['model_minus_truth_cosine']:+.4f} | "
                f"{r['mean_first_principal_angle_deg']:.2f} | {r['gat_vae_cosine']:+.4f} | {r['gat_vae_first_angle_deg']:.2f} |"
            )

    ct_df = _load_csv(root / "cross_tissue_leak_free_summary.csv")
    ct_meta = _load_json(root / "cross_tissue_leak_free_meta.json")
    if ct_df is not None and not ct_df.empty:
        lines.extend(["", "## Symmetric 6-Fold Cross-Tissue Leak-Free & Scale-Aware Audit (Hippocampus + SPAC-seq)", ""])
        if ct_meta:
            lines.append(
                f"Mean zero-control entry fraction across expressed genes: "
                f"Hippocampus 3-fold = {ct_meta.get('hippo_ctrl_zero_frac_mean', float('nan'))*100:.1f}%, "
                f"SPAC-seq 3-fold = {ct_meta.get('spac_ctrl_zero_frac_mean', float('nan'))*100:.1f}%. "
                f"SPAC-seq near/far distance stratification: `{ct_meta.get('spac_near_far_distance_status', 'non_estimable (0/9 folds)')}`. "
                "Across BOTH tissues, a zero-biology constant `+0.001` dummy beats every evaluated model under unmodified `1e-6` LFC "
                "(and retains residual rank monotonicity under `shifted_log1p_vst` via `1/(ctrl+s)`), "
                "whereas strictly zero-leak `direct_additive` delta (`pred - ctrl`) eliminates the dummy (`Spearman = 0.000`, `cosine = 0.000`, `R² = 0.00%`, `PR = 0.00`)."
            )
            lines.append("")
        lines.append("| Tissue | Scoring Mode | Model | Arm | All-Gene ρ | Cosine | Amp Ratio | R² (%) | PR |")
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|")
        for _, r in ct_df.iterrows():
            lines.append(
                f"| {r['tissue']} | {r['scoring_mode']} | {r['model']} | {r['arm']} | "
                f"{r['all_gene_spearman_median']:+.4f} | {r['mean_cosine']:+.4f} | "
                f"{r['median_amp_ratio']:.4f} | {r['median_r2']*100:+.2f}% | {r['effective_dim_pr']:.2f} |"
            )

    d8_int_sum = _load_csv(root / "d8" / "d8_interventional_summary.csv")
    if d8_int_sum is not None and not d8_int_sum.empty:
        lines.extend(["", "## D8 Held-Out Simulator Positive Control (Perturbation-Paired `SimGNN_interv` vs `SimGNN_obs`)", ""])
        lines.append(
            "Evaluated on independent held-out simulation seeds (`eval_seed = seed + 50000`, 3 seeds/γ). "
            "This demonstrates within the simulated system that training directly on perturbation-paired center→neighbor deltas avoids niche-driven dimensionality collapse (`PR = 13.7` vs `2.9` at `γ = 2.50`) and recovers higher directional fidelity (`cos = 0.420` vs `0.163`, `>3.8x` at `γ = 4.00`), while still hitting a measurement-noise SNR limit at `γ >= 6.5`; real-tissue efficacy remains an open question."
        )
        lines.append("")
        sub_int_tbl = d8_int_sum[d8_int_sum["arm"] == "hard_zero"].sort_values(["gamma_niche_to_causal", "model"])
        lines.append("| γ | Model (`hard_zero`) | Truth PR | Pred PR | Amp Ratio | R² (%) | Cos to Truth | DE Spearman |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
        for _, r in sub_int_tbl.iterrows():
            lines.append(
                f"| {r['gamma_niche_to_causal']:.2f} | {r['model']} | {r['truth_pr']:.2f} | {r['pred_pr']:.2f} | "
                f"{r['amp_ratio']:.3f} | {r['r2']*100:+.1f}% | {r['cos_truth']:+.3f} | {r['de_spearman']:+.3f} |"
            )

    lines.extend(
        [
            "",
            "## Benchmark Hygiene Checklist & Future Directions",
            "",
            "### 1. Zero-Leak Evaluation Contract for Spatial Perturbation Benchmarks",
            "- **Score strictly additive deltas (`pred_lin - ctrl_lin`) alongside scale-aware $R^2$ and amplitude ratio**: "
            "Both `log2((x + 1e-6)/(ctrl + 1e-6))` and `shifted_log1p` share the observed control vector in their denominator (`1/(ctrl + s)`), "
            "allowing a zero-biology constant shift (`+0.001`) to achieve high rank correlation across both Hippocampus (`+0.444` all-gene ρ, `29.5%` R²) and SPAC-seq (`+0.230` all-gene ρ, `25.5%` R²). "
            "Always report a constant-shift dummy control and verify it scores zero under the primary metric.",
            "- **Always pair rank metrics with scale-aware metrics (`D2`) and debiased dimensionality (`D1`)**: "
            "Rank correlation hides 22x–163x amplitude collapse (`R² <= 2.6%`) and raw participation ratios (`14.3`) inflate sampling noise over a `1.09`-dimensional reproducible signal.",
            "- **Include training-free spatial smoothers (`D5`) and multi-ring distance decay (`D4`)**: "
            "Any model claiming to learn paracrine signaling should outperform training-free neighbor smoothers (`S1`/`S2`) and show positive, distance-decaying Ring 1 → Ring 2 → Ring 3 gain under zero-leak scoring.",
            "- **Report non-estimable slices explicitly**: In SPAC-seq, near/far distance stratification had 0 eligible centers across all 9 folds and must be reported as non-estimable rather than evidence of no distance effect.",
            "",
            "### 2. Modeling & Experimental Directions to Break the D8 Identifiability Barrier",
            "- **Interventional, perturbation-explicit training**: Because observational reconstruction cannot separate shared niche co-expression ($B$) from causal paracrine edges ($A$) once $\\gamma = \\|B\\|/\\|A\\| > 1$ (`D6`, `D8`), "
            "future architectures should train directly on perturbation-paired deltas ($\\Delta x_{\\text{center}} \\to \\Delta x_{\\text{neighbor}}$) or use guide identity as an instrumental variable combining perturbation conditioning with spatial message passing.",
            "- **Higher-SNR secreted-ligand benchmarks**: Because untargeted genome-wide knockouts exhibit very weak reproducible trans-cellular SNR (`D1` cross-half PR `1.09`, `D4` Ring-1 VST split-half cosine `+0.0021`), "
            "next-generation benchmarks should prioritize known secreted-ligand / cytokine knockouts with higher replicate cell counts or curated ligand-receptor panels where $1/\\gamma$ is identifiable.",
            "",
            "## Figures Generated",
            "",
        ]
    )
    for fp in figs:
        lines.append(f"- `{fp}`")

    (root / "D1_D8_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return board


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    board = summarize(args.root)
    print(json.dumps(board["day2_decision_point"], indent=2), flush=True)


if __name__ == "__main__":
    main()
