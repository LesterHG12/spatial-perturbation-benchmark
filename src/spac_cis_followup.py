"""Targeted lung cis QC using fixed model genes and mouse/subtype blocking."""
from time import perf_counter

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from src.cis_qc import bh_adjust
from src.phase2_runtime import save_json
from src.prepare_spac_seq_raw import DESTINATION, NTC
from src.spac_ceiling import extract_rows
from src.spac_replication import OUT
from src.trans_pools import PSEUDOCOUNT

FOLLOWUP = OUT / "cpu_followup"


def focus_loci():
    data = pd.read_csv(OUT / "transport_all_models.csv")
    return sorted(data.loc[data.lung_high_tier & data.common_modeled_target, "locus"].unique())


def modeled_panel(var):
    with h5py.File("data/processed/phase2_input.h5", "r") as f:
        genes = ad.io.read_elem(f["genes_all"]).astype(str)
        features = f["full_gene_indices"][:][f["fold_features/GSM9659883"][:]]
    symbols = var.gene_symbol.astype(str)
    unique = ~symbols.duplicated(keep=False)
    cols = pd.Series(np.flatnonzero(unique), index=symbols[unique]).reindex(genes[features]).dropna()
    return cols.index.to_numpy(), cols.to_numpy(dtype=int)


def blocked_ranks(x, blocks, columns):
    u = np.zeros(len(columns))
    variance = np.zeros(len(columns))
    for cases, controls in blocks:
        a = x[cases][:, columns].toarray()
        b = x[controls][:, columns].toarray()
        n_a, n_b = len(a), len(b)
        n = n_a + n_b
        ranks = rankdata(np.vstack([a, b]), axis=0, method="average") - (n + 1) / 2
        u += ranks[:n_a].sum(0) / (n + 1)
        variance += np.square(ranks).sum(0) * n_a * n_b / (n * (n - 1) * (n + 1)**2)
    z = np.divide(u, np.sqrt(variance), out=np.zeros_like(u), where=variance > 0)
    return z, 2 * norm.sf(np.abs(z))


def run():
    start = perf_counter()
    FOLLOWUP.mkdir(exist_ok=True, parents=True)
    loci = focus_loci()
    with np.load(OUT / "strict_matches.npz", allow_pickle=False) as saved:
        eligible, clean, library = (saved[k] for k in ("eligible", "clean_80", "library"))
    with h5py.File(DESTINATION, "r") as f:
        obs, var = (ad.io.read_elem(f[k]) for k in ("obs", "var"))
        genes, columns = modeled_panel(var)
        target = obs.guide_target.astype(str).to_numpy()
        eligible &= obs.author_cell_type_available.to_numpy()
        single = eligible & (obs.n_targeting_guides.to_numpy() == 1)
        ntc = eligible & (target == NTC)
        clean &= eligible & obs.guide_umi_count.eq(0).to_numpy()
        rng = np.random.default_rng(714)
        by_locus = {locus: [] for locus in loci}
        block_audit = []
        for (mouse, subtype), rows in obs.iloc[np.flatnonzero(eligible)].groupby(
            ["mouse_id", "cell_type"], observed=True,
        ).groups.items():
            ids = obs.index.get_indexer(rows)
            safe = ids[ntc[ids]]
            controls = safe if len(safe) >= 10 else ids[clean[ids]]
            # Restrict only fallback controls, once per stratum, without using RNA values.
            if len(safe) < 10 and len(controls) > 256:
                controls = np.sort(rng.choice(controls, 256, replace=False))
            for locus in loci:
                cases = ids[single[ids] & (target[ids] == locus)]
                if not len(cases):
                    continue
                block_audit.append({"locus": locus, "mouse": str(mouse), "cell_type": str(subtype),
                                    "cases": len(cases), "controls": len(controls), "ntc_available": len(safe),
                                    "method": "same_stratum_ntc" if len(safe) >= 10 else "strict_clean_fallback"})
                if len(controls):
                    by_locus[locus].append((cases, controls))
        needed = np.unique(np.concatenate([r for blocks in by_locus.values() for pair in blocks for r in pair]))
        x = extract_rows(ad.io.sparse_dataset(f["X"]), needed, library)[:, columns].tocsr()
    all_results, summary = [], []
    for i, (locus, blocks) in enumerate(by_locus.items()):
        pairs = [(np.searchsorted(needed, a), np.searchsorted(needed, b)) for a, b in blocks]
        assert pairs, locus
        n_case = sum(len(a) for a, _ in pairs)
        n_control = sum(len(b) for _, b in pairs)
        detected = sum(x[a].getnnz(0) + x[b].getnnz(0) for a, b in pairs) / (n_case + n_control)
        tested = np.flatnonzero(detected >= .05)
        case = sum(np.asarray(x[a].mean(0)).ravel() * (len(a) / n_case) for a, _ in pairs)
        control = sum(np.asarray(x[b].mean(0)).ravel() * (len(a) / n_case) for a, b in pairs)
        lfc = np.log2((case + PSEUDOCOUNT) / (control + PSEUDOCOUNT))
        z, p = blocked_ranks(x, pairs, tested)
        fdr = bh_adjust(p)
        target_row = int(np.flatnonzero(genes == locus)[0])
        target_idx = np.flatnonzero(tested == target_row)
        counts = {"locus": locus, "n_case": n_case, "n_control": n_control, "n_supported_strata": len(pairs),
                  "n_tested_genes": len(tested), "n_degs_fdr10": int((fdr < .10).sum()),
                  "n_degs_descriptive": int(((p < .05) & (np.abs(lfc[tested]) > .5)).sum()),
                  "target_lfc": float(lfc[target_row]), "target_tested": bool(len(target_idx)),
                  "target_fdr": float(fdr[target_idx[0]]) if len(target_idx) else np.nan}
        summary.append(counts)
        all_results.append(pd.DataFrame({"locus": locus, "gene": genes[tested], "detection": detected[tested],
                                         "lfc": lfc[tested], "z": z, "p": p, "fdr": fdr}))
        if (i + 1) % 10 == 0:
            print(f"T02 cis QC: {i+1}/{len(by_locus)} loci", flush=True)
    report = pd.DataFrame(summary)
    report.to_csv(FOLLOWUP / "cis_summary.csv", index=False)
    pd.DataFrame(block_audit).to_csv(FOLLOWUP / "cis_strata.csv", index=False)
    pd.concat(all_results, ignore_index=True).to_parquet(FOLLOWUP / "cis_gene_tests.parquet", index=False)
    save_json(FOLLOWUP / "cis_audit.json", {
        "n_loci": len(loci), "modeled_panel_size": len(genes), "n_used_expression_rows": len(needed),
        "scope": "41 common checkpoint-addressable high-tier loci; source bins not conditioned on successful trans matching",
        "method": "tie-corrected van Elteren on library-normalized counts, mouse and published bin label strata",
        "control_rule": ">=10 same-stratum NTCs, else up to 256 guide-negative >80 um clean bins",
        "tested_rule": ">=5% detection in case/control union; BH within locus over the fixed modeled panel",
        "n_target_tested": int(report.target_tested.sum()), "n_target_lfc_negative": int((report.target_lfc < 0).sum()),
        "n_negative_target_fdr10": int(((report.target_lfc < 0) & (report.target_fdr < .10)).sum()),
        "wall_seconds": perf_counter() - start,
    })
    print(report.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
