"""Block-preserving center spectral null for frozen lung checkpoint responses."""
from time import perf_counter

import numpy as np
import pandas as pd

from src.phase2_runtime import save_json
from src.phase3_math import BANDS, orthogonal_block
from src.spac_cis_followup import FOLLOWUP

PERMUTATIONS = 200


def residualize(values, strata):
    values = np.asarray(values, dtype=np.float64)
    means = np.stack([values[ids].mean(0) for ids in strata])
    rows = np.repeat(np.arange(len(strata)), [len(ids) for ids in strata])
    return values - means[rows[np.concatenate(strata).argsort()]]


def diagnostic(responses, xy, labels):
    strata = [np.flatnonzero(labels == locus) for locus in np.unique(labels)]
    n = len(labels)
    rng = np.random.default_rng(42)
    projected_xy = xy - xy.mean(0)
    basis = np.zeros((n, 0))
    slices = {}
    for name, low, high in BANDS:
        direction = rng.normal(size=(8, 2))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        freq = rng.uniform(max(low, 1e-7), high, size=8)
        phase = 2 * np.pi * projected_xy @ (direction * freq[:, None]).T
        features = residualize(np.column_stack((np.sin(phase), np.cos(phase))), strata)
        block = orthogonal_block(features, basis)
        slices[name] = slice(basis.shape[1], basis.shape[1] + block.shape[1])
        basis = np.column_stack([basis, block])
    np.testing.assert_allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-8)
    for ids in strata:
        np.testing.assert_allclose(basis[ids].sum(0), 0, atol=1e-7)
    rng = np.random.default_rng(6349)
    permutations = np.tile(np.arange(n), (PERMUTATIONS, 1))
    for ids in strata:
        permutations[:, ids] = ids[rng.random((PERMUTATIONS, len(ids))).argsort(axis=1)]
    assert np.array_equal(labels[permutations], np.broadcast_to(labels, permutations.shape))
    draws = basis[permutations, slices["macro"]]
    records = []
    for method, response in responses.items():
        centered = residualize(response, strata)
        gram = centered @ centered.T
        total = float(np.trace(gram))
        identity = {"intervention": method, "n_centers": n, "n_loci": len(strata),
                    "n_singleton_loci": sum(len(ids) == 1 for ids in strata),
                    "macro_rank": slices["macro"].stop, "n_permutations": PERMUTATIONS, "total_energy": total}
        if total <= 1e-20:
            records.append(identity)
            continue
        observed = {name: float(np.square(basis[:, band].T @ centered).sum() / total) for name, band in slices.items()}
        null = (draws * (gram @ draws)).sum((1, 2)) / total
        records.append({**identity, **{f"{name}_centered_fraction": value for name, value in observed.items()},
                        "macro_null_mean": float(null.mean()), "macro_null_sd": float(null.std(ddof=1)),
                        "macro_excess": observed["macro"] - float(null.mean()),
                        "macro_p_upper": float((1 + (null >= observed["macro"] - 1e-12).sum()) / (PERMUTATIONS + 1))})
    return records


def export(kind, context, shifts, methods, started):
    results = {method: response for method, response in zip(methods, shifts)}
    results["observed"] = context.spectral_truth
    frame = pd.DataFrame(diagnostic(results, context.spectral_xy, context.loci[context.case_labels]))
    full = frame.assign(model=kind, heldout_mouse="M003")
    full.to_csv(FOLLOWUP / f"spectral_{kind}.csv", index=False)
    save_json(FOLLOWUP / f"spectral_{kind}_audit.json", {
        "model": kind, "wall_seconds": perf_counter() - started, "n_genes": len(context.genes),
        "scope": "same 41 loci and previously sampled M003 centers; exact ring means",
        "centering": "Subtract gene and spatial-feature means separately within each locus",
        "permutation": "Shuffle center positions only within their locus; preserve receiver rings and outcome rows",
        "pooling": "Energy is pooled across locus-centered rows; stronger ring shifts contribute more",
    })
    print(full[["model", "intervention", "n_centers", "macro_excess", "macro_p_upper"]].to_string(index=False),
          flush=True)
