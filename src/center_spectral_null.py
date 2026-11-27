"""Center-blocked RFF diagnostic on intact ring-mean response profiles."""
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd

from src.phase3_math import orthogonal_block

OUTPUT = Path("outputs/phase4_cpu_audits")
MOUSE = "GSM9659883"
PERMUTATIONS = 200


def center_null(response, xy, seed=6042, cap=None):
    n = len(xy)
    data = np.asarray(response, dtype=np.float64) - np.mean(response, axis=0, dtype=np.float64)
    gram = data @ data.T
    total = float(np.trace(gram))
    rff_rng = np.random.default_rng(42)
    directions = rff_rng.normal(size=(8, 2))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    frequencies = rff_rng.uniform(1e-7, .004, size=8)
    phase = 2 * np.pi * (xy.astype(float) - xy.mean(0, dtype=float)) @ (directions * frequencies[:, None]).T
    q = orthogonal_block(np.column_stack((np.sin(phase), np.cos(phase))), np.ones((n, 1)) / np.sqrt(n))
    uncapped_rank = q.shape[1]
    if cap is not None:
        q = q[:, :cap]
    rank = q.shape[1]
    result = {"n_centers": n, "macro_rank": rank, "uncapped_macro_rank": uncapped_rank,
              "n_permutations": PERMUTATIONS,
              "null_rank_fraction": rank / (n - 1) if n > 1 else np.nan}
    if total <= 1e-20 or not 0 < rank < n - 1:
        return {**result, "zero_or_saturated": True, "centered_macro_energy_fraction": np.nan,
                "rho_macro_null": np.nan, "rho_macro_excess": np.nan}
    observed = float(np.sum(q * (gram @ q)) / total)
    rng = np.random.default_rng(seed)
    permutation = np.stack([rng.permutation(n) for _ in range(PERMUTATIONS)])
    shuffled = q[permutation]
    residual = np.sum(shuffled * (gram @ shuffled), axis=(1, 2)) / total
    return {**result, "zero_or_saturated": False, "centered_macro_energy_fraction": observed,
            "rho_macro_null": float(residual.mean()), "rho_macro_excess": observed - float(residual.mean()),
            "rho_macro_null_sd": float(residual.std(ddof=1)), "rho_macro_null_p95": float(np.quantile(residual, .95)),
            "permutation_p_upper": float((1 + (residual >= observed - 1e-12).sum()) / (PERMUTATIONS + 1))}


def geometry():
    with h5py.File("data/processed/phase3_input.h5") as saved:
        xy = saved["xy_um"][:]
        groups = {locus: (group.attrs["receiver_pool"], group["rows"][:])
                  for locus, group in saved["spectral"].items()}
    return xy, groups


def t08():
    manifest = json.loads(Path("outputs/primary_evaluation_loci.json").read_text())
    xy, groups = geometry()
    with np.load("data/processed/phase2_graphs/evaluation.npz") as pack:
        centers, case = pack["centers"], pack["case_index"]
    records, capped = [], []
    with h5py.File("outputs/phase1_center_trans_profiles.h5") as profiles:
        for pool_id, pool in enumerate(("All", "Neuronal", "Glial")):
            group = profiles[pool]
            obs_cases = ad.io.sparse_dataset(group["case_linear"])
            obs_controls = ad.io.sparse_dataset(group["control_linear"])
            observed_ids = pd.Index(group["centers"][:])
            for filename, models in (("cellina_mlp", ["cellina_mlp"]), ("cellina_gat", ["cellina_gat"]),
                                     ("spatialprop", ["spatialprop_raw", "spatialprop_tempered"])):
                with h5py.File(f"outputs/phase2_receiver_deltas/{filename}_{MOUSE}.h5") as saved:
                    lookup = pd.Index(saved["global_case_indices"][:])
                    for locus, (receiver_pool, rows) in groups.items():
                        if pool != receiver_pool:
                            continue
                        cases, counts = np.unique(case[rows], return_counts=True)
                        local = lookup.get_indexer(cases)
                        pos = observed_ids.get_indexer(centers[cases])
                        assert (local >= 0).all() and (pos >= 0).all()
                        np.testing.assert_array_equal(saved["receiver_counts"][pool_id, local], counts)
                        np.testing.assert_array_equal(group["receiver_counts"][pos], counts)
                        identity = {"locus": locus, "receiver_pool": pool, "primary": locus in manifest["high_loci"]}
                        if filename == "cellina_mlp":
                            obs = (obs_cases[pos] - obs_controls[pos]).toarray()
                            row = {**identity, "model": "observed_trans", "intervention": "observed",
                                   **center_null(obs, xy[centers[cases]])}
                            records.append(row)
                            if row["macro_rank"] == len(cases) - 1:
                                capped.append({**row, **center_null(obs, xy[centers[cases]], cap=4)})
                        for model in models:
                            response = saved[f"{model}/hard_zero"][pool_id, local, :]
                            row = {**identity, "model": model, "intervention": "hard_zero",
                                   **center_null(response, xy[centers[cases]])}
                            records.append(row)
                            if row["macro_rank"] == len(cases) - 1:
                                capped.append({**row, **center_null(response, xy[centers[cases]], cap=4)})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(records)
    table.to_csv(OUTPUT / "t08_center_null.csv", index=False)
    pd.DataFrame(capped).to_csv(OUTPUT / "t08_center_null_capped.csv", index=False)
    print(table[table.primary].groupby("model")[["centered_macro_energy_fraction", "rho_macro_null",
                                              "rho_macro_excess"]].mean().to_string(), flush=True)


if __name__ == "__main__":
    t08()
