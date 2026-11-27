"""Vector figures for the hippocampal benchmark."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.phase4_metrics import MANIFEST

FIGURES = Path("outputs/paper_figures")
COLORS = {"cellina_mlp": "#00689E", "cellina_gat": "#D55E00", "refspatialvae": "#008673"}
NAMES = {"cellina_mlp": "Cellina MLP", "cellina_gat": "Cellina GAT", "refspatialvae": "RefSpatialVAE"}
INK = "#253448"


def axes_style(ax, panel=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#93A0AE")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DEE5EB", linewidth=.65)
    if panel:
        ax.text(-.13, 1.11, panel, transform=ax.transAxes, fontweight="bold", fontsize=12, color=INK)


def save(fig, filename):
    fig.savefig(FIGURES / filename, bbox_inches="tight", metadata={"Creator": "Spatial perturbation benchmark"})
    plt.close(fig)


def ceiling(scores, loci, high):
    vanilla = scores[scores.arm.eq("Vanilla")]
    x = np.arange(len(loci))
    fig, ax = plt.subplots(figsize=(11.6, 3.9), layout="constrained")
    for offset, locus in enumerate(loci):
        if locus not in high:
            ax.axvspan(offset - .5, offset + .5, color="#F0F3F6", linewidth=0)
    reliability = vanilla.drop_duplicates("locus").set_index("locus").loc[loci, "r_ceil_full"]
    ax.plot(x, reliability, "D-", markersize=4, linewidth=1.4, color="#545660", label="Full-cohort ceiling")
    for (model, color), marker in zip(COLORS.items(), ("o", "s", "^")):
        values = vanilla[vanilla.model == model].set_index("locus").loc[loci, "de_weighted_primary"]
        ax.plot(x, values, marker=marker, markersize=4, lw=1.1, color=color, label=NAMES[model])
    ax.axhline(0, linestyle="--", color="#7A8795", lw=1.1, label="Four T04 null baselines")
    ax.set_xticks(x, loci, rotation=42, ha="right")
    ax.set(xlabel="Targeted locus (gray bands indicate lower reproducibility)", ylabel="Correlation or ceiling",
           title="Reliability ceilings and vanilla zero-shot performance")
    axes_style(ax)
    ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.36))
    save(fig, "fig1_ceiling_and_baselines.pdf")


def mechanism(scores):
    fig, ax = plt.subplots(1, 3, figsize=(13.1, 3.9), layout="constrained")
    chosen = ["Gfap", "Sh3gl2", "Tbk1", "Srf", "Cfap410"]
    values = scores[scores.main_ladder & scores.arm.isin(["Vanilla", "Oracle Full", "Oracle Secretome"])]
    values = values.groupby(["locus", "arm"]).out_of_mouse_de_rho.mean().unstack().loc[chosen]
    x = np.arange(len(chosen))
    for j, (arm, label, color) in enumerate(zip(
        ["Vanilla", "Oracle Full", "Oracle Secretome"], ["Hard zero", "Oracle Full", "Oracle Secretome"],
        ["#748391", "#00689E", "#008673"],
    )):
        ax[0].bar(x + (j - 1) * .24, values[arm], width=.24, color=color, label=label)
    ax[0].set_xticks(x, chosen, rotation=30, ha="right")
    ax[0].set(title="Measured sender profiles", ylabel="Independent-panel Spearman ρ")
    ax[0].legend(loc="upper center", bbox_to_anchor=(.5, -.27), ncol=2, frameon=False)
    ax[0].axhline(0, color="#93A0AE", linewidth=.7)
    corrected = pd.read_csv("outputs/phase4_cpu_audits/t11_center_null_including_capped_pairs.csv")
    mean = corrected.groupby("model")[["rho_macro_excess_vanilla", "rho_macro_excess_t11"]].mean().loc[list(COLORS)]
    x = np.arange(len(mean))
    ax[1].bar(x - .18, 100 * mean.iloc[:, 0], .36, color="#748391", label="Vanilla")
    ax[1].bar(x + .18, 100 * mean.iloc[:, 1], .36, color="#00689E", label="T11")
    ax[1].set_xticks(x, ["MLP", "GAT", "RefVAE"])
    ax[1].set(title="Macro drift after null correction", ylabel="Excess centered macro energy (%)")
    ax[1].axhline(0, color="#93A0AE", linewidth=.7)
    ax[1].legend(loc="upper center", bbox_to_anchor=(.5, -.27), ncol=2, frameon=False)
    jacobian = [json.loads(Path(f"outputs/phase3_jacobian/{m}_audit.json").read_text())
                for m in ("cellina_mlp", "cellina_gat", "spatialprop")]
    bottom = np.zeros(3)
    for field, label, color in (("lr_union_mass_fraction", "LIANA LR", "#008673"),
                                ("strict_intracellular_mass_fraction", "Intracellular", "#D55E00"),
                                ("other_or_unknown_mass_fraction", "Other / unknown", "#B7C2CD")):
        height = 100 * np.array([r[field] for r in jacobian])
        ax[2].bar(x, height, .55, bottom=bottom, color=color, label=label)
        bottom += height
    ax[2].set_xticks(x, ["MLP", "GAT", "SpatialProp"])
    ax[2].set(title="Cross-cell Jacobian mass", ylabel="Squared gradient mass (%)", ylim=(0, 105))
    ax[2].legend(loc="upper center", bbox_to_anchor=(.5, -.27), ncol=2, frameon=False)
    for axis, tag in zip(ax, "ABC"):
        axes_style(axis, tag)
    save(fig, "fig2_mechanistic_diagnosis.pdf")


def ladder(summary):
    fig, axes = plt.subplots(1, 3, figsize=(14.1, 4), layout="constrained")
    arms = ["Vanilla", "T_cis", "T11", "T12a", "T12b", "Oracle Full", "Oracle Secretome"]
    names = ["Vanilla", "+ T_cis", "+ T11", "+ Mask", "+ Adapter", "Oracle\nFull", "Oracle\nSecretome"]
    for a, (field, label, title) in zip(axes, [
        ("pct_ceiling_recovered", "Continuity ceiling recovery (%)", "Frozen Phase 1 panels"),
        ("all_gene_systema_rho", "Unweighted Spearman ρ", "All expressed genes"),
        ("out_of_mouse_de_rho", "Unweighted Spearman ρ", "Mice 1 and 3 discovery panel"),
    ]):
        for model, color in COLORS.items():
            y = summary[summary.model.eq(model)].set_index("arm")[field].reindex(arms)
            a.plot(np.arange(4), y.iloc[:4], "o-", color=color, lw=1.4, ms=4, label=NAMES[model])
            if pd.notna(y.iloc[4]):
                a.plot([3, 4], y.iloc[3:5], "o-", color=color, lw=1.4, ms=4)
            a.plot([5, 6], y.iloc[5:], "D:", color=color, lw=1.3, ms=3.8)
        a.axvline(4.5, color="#B7C2CD", linewidth=.8)
        a.set_xticks(np.arange(7), names, rotation=32, ha="right")
        a.set(title=title, ylabel=label)
        axes_style(a)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    save(fig, "fig3_ablation_ladder.pdf")


def identifiability(ident):
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.7), layout="constrained")
    correlation = pd.read_csv("outputs/phase4_identifiability_correlations.csv")
    rho = correlation.query("predictor == 'I_g' and endpoint == 'naive' and metric == 'out_of_mouse_de_rho'").spearman.item()
    for flag, color, marker, label in ((False, "#00689E", "o", "Other loci"), (True, "#D55E00", "s", "Directed regulon")):
        keep = ident.has_directed_regulon.eq(flag)
        ax[0].scatter(ident.I_g[keep], ident.naive_out_of_mouse_de_rho[keep], color=color, marker=marker, s=32, label=label)
    for row in ident[ident.locus.isin(["Srf", "Olig2", "Lrrk2", "Cfap410"])].itertuples():
        offset = (-10, 8) if row.locus == "Lrrk2" else (4, 4)
        ax[0].annotate(row.locus, (row.I_g, row.naive_out_of_mouse_de_rho), xytext=offset,
                       textcoords="offset points", fontsize=8)
    ax[0].set(xscale="log", xlabel="Observational identifiability I(g)", ylabel="Independent-panel zero-shot ρ",
              title=f"Zero-shot performance across loci (ρ = {rho:+.2f})")
    ax[0].legend(frameon=False, loc="lower right")
    cis = pd.read_csv("outputs/phase4_cpu_audits/t10_cis_validation.csv")
    cis = cis[~cis.locus.isin(["Srf", "Olig2"])].sort_values("sign_agreement_shifted")
    y = 100 * cis.sign_agreement_shifted.to_numpy()
    ax[1].bar(np.arange(len(cis)), y, color="#00689E", alpha=.83)
    ax[1].axhline(50, color="#748391", ls=":", linewidth=1.15, label="50% reference")
    ax[1].axhline(y.mean(), color="#D55E00", ls="--", linewidth=1.25, label=f"Mean {y.mean():.1f}%")
    ax[1].set_xticks(np.arange(len(cis)), cis.locus, rotation=42, ha="right")
    ax[1].set(title="Non-TF cis sign agreement", ylabel="Agreement on shifted, tested genes (%)", ylim=(0, 72))
    ax[1].legend(frameon=False, loc="upper right")
    for axis, tag in zip(ax, "AB"):
        axes_style(axis, tag)
    save(fig, "fig4_identifiability_limit.pdf")


def figures(scores, summary, ident):
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 9,
                         "axes.titleweight": "bold", "text.color": INK, "axes.labelcolor": INK})
    manifest = json.loads(MANIFEST.read_text())
    ceiling(scores, manifest["all_loci"], manifest["high_loci"])
    mechanism(scores)
    ladder(summary)
    identifiability(ident)
