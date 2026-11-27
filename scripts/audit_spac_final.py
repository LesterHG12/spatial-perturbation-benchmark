"""Final CPU checks of the M003 scoring panels, supervised sign, and cis control."""
import argparse
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(".cache/numba").resolve()))

import h5py
import numpy as np
import pandas as pd

from scripts.stage_spac_gpu_scoring import rho, score
from src.spac_ceiling import profile
from src.trans_pools import PSEUDOCOUNT, systema

ROOT = Path("outputs/spac_replication/gpu_indomain")
ENGAGING = ROOT / "mit_engaging"
ABLATION = ENGAGING / "ablation"
OUT = ENGAGING / "final_cpu_audit"
MOUSE = "M003"
MODELS = ("cellina_mlp", "cellina_gat", "refspatialvae")


def contrast(c, delta, i, ids, with_clips=False):
    pooled = np.stack([np.average(delta[selected], axis=0, weights=c["precision"][ids][selected])
                       for j in range(len(c["loci"])) if (selected := c["positions"][ids] == j).any()])
    control = c["control_mean"][i]
    prediction = control + pooled
    lfc = np.log2((np.maximum(prediction, 0.) + PSEUDOCOUNT) / (control + PSEUDOCOUNT))
    return (lfc, prediction < 0) if with_clips else lfc


def audit_scoring():
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "scoring_contract.npz") as inputs:
        c = dict(inputs)
    i = np.flatnonzero(c["animals"] == MOUSE).item()
    ids = np.flatnonzero(c["mice"] == MOUSE)
    high = np.flatnonzero(np.isin(c["loci"], c["high"]))
    families = (c["targets"], int(c["ntc"]))
    a, w, b = c["frozen_ids"], c["frozen_weights"], c["independent_ids"][i]
    n = len(c["genes"])
    assert len(set(c["genes"])) == n and (w > 0).all() and np.isfinite(w).all()
    assert all(len(set(row)) == 200 for row in a) and a.min() >= 0 and a.max() < n
    np.testing.assert_allclose(w.sum(1), 1., atol=1e-10)
    with np.load(ROOT / "cohort_manifest.npz") as manifest, h5py.File(
            "outputs/spac_replication/cpu_followup/multiring_moments.h5", "r") as moments:
        np.testing.assert_array_equal(manifest["genes"], c["genes"])
        cols = manifest["gene_indices"]
        cache = [moments["knn_15"][mouse] for mouse in c["animals"]]
        data = np.stack([group["moments"][:][..., cols] for group in cache])
        weight = np.stack([group["weight"][:] for group in cache])
        squared = np.stack([group["weight_squared"][:] for group in cache])
    from scripts.stage_spac_gpu_scoring import panels

    all_mice = tuple(range(len(cache)))
    other_mice = tuple(j for j in all_mice if j != i)
    _, rebuilt, rebuilt_w = panels(data, weight, squared, all_mice, *families)
    _, independent, independent_w = panels(data, weight, squared, other_mice, *families)
    np.testing.assert_array_equal(a, rebuilt)
    np.testing.assert_array_equal(b, independent)
    np.testing.assert_allclose(w, rebuilt_w)
    y_raw = profile(data, weight, squared, [i])
    y = c["truth"][i]
    np.testing.assert_allclose(systema(y_raw, *families), y)
    np.testing.assert_allclose(y, y_raw - y_raw[c["targets"]].mean(0), atol=1e-12)
    before, after, rows = [], [], []
    for model in MODELS:
        with np.load(ABLATION / model / "predictions.npz") as saved:
            np.testing.assert_array_equal(saved["genes"], c["genes"])
            np.testing.assert_array_equal(saved["centers"], c["centers"][ids])
            for arm in ("hard_zero", "tcis", "t11_tcis", "t12a_tcis", "t12b_tcis", "oracle_full", "oracle_secretome"):
                raw = contrast(c, saved[arm], i, ids)
                p = systema(raw, *families)
                for k in high:
                    # Compare ties explicitly: held-out exact zeros and rare pseudocount-dominated genes.
                    shared = np.intersect1d(a[k], b[k])
                    only_a, only_b = np.setdiff1d(a[k], b[k]), np.setdiff1d(b[k], a[k])
                    rows.append((model, arm, c["loci"][k], len(shared), 1 / np.square(w[k]).sum(),
                                 rho(p[k, a[k]], y[k, a[k]], w[k]), rho(p[k, a[k]], y[k, a[k]]),
                                 rho(p[k, b[k]], y[k, b[k]], independent_w[k]), rho(p[k, b[k]], y[k, b[k]]),
                                 rho(p[k, shared], y[k, shared]), rho(p[k, only_a], y[k, only_a]),
                                 rho(p[k, only_b], y[k, only_b]),
                                 rho(raw[k, a[k]], y_raw[k, a[k]], w[k]),
                                 rho(raw[k, b[k]], y_raw[k, b[k]])))
    ladder = pd.DataFrame(rows, columns=["model", "arm", "locus", "panel_overlap", "effective_frozen_genes",
                                          "frozen_weighted", "frozen_unweighted", "oom_weighted", "oom_unweighted",
                                          "shared_unweighted", "frozen_only_unweighted", "oom_only_unweighted",
                                          "frozen_weighted_uncentered", "oom_unweighted_uncentered"])
    verified = pd.read_csv(ABLATION / "spac_indomain_ablation_ladder.csv").query("heldout_mouse == @MOUSE")
    check = ladder.merge(verified, left_on=["model", "arm", "locus"], right_on=["model", "intervention", "locus"], validate="one_to_one")
    assert len(check) == len(ladder)
    np.testing.assert_allclose(check.frozen_weighted, check.de_weighted_primary, atol=1e-12)
    np.testing.assert_allclose(check.oom_unweighted, check.out_of_mouse_de_rho, atol=1e-12)
    ladder.to_csv(OUT / "panel_decomposition.csv", index=False)
    print(ladder.groupby("arm").mean(numeric_only=True).round(4).to_string(), flush=True)

    folder = ENGAGING / "imported_full_results/spac-concert/results/training" / MOUSE / "concert"
    with np.load(folder / "ring_predictions.npz") as saved:
        np.testing.assert_array_equal(saved["centers"], c["centers"][ids])
        np.testing.assert_array_equal(saved["genes"], c["genes"])
        delta = saved["predictions"]
    native = score(c, c["centers"][ids], c["genes"], delta, "delta")
    archived = pd.read_csv(folder / "benchmark.csv")
    for metric in ("de_weighted_primary", "all_gene_systema_rho", "out_of_mouse_de_rho"):
        np.testing.assert_allclose(native[metric], archived[metric], atol=1e-12)
    ntc = c["positions"][ids] == families[1]
    assert np.max(np.abs(delta[ntc])) < 1e-5
    raw, clipped_native = contrast(c, delta, i, ids, with_clips=True)
    residual = systema(raw, *families)
    for k in high:
        before.append(rho(raw[k, b[k]], y_raw[k, b[k]]))
        after.append(rho(residual[k, b[k]], y[k, b[k]]))
    flipped = score(c, c["centers"][ids], c["genes"], -delta, "delta")
    _, clipped_negated = contrast(c, -delta, i, ids, with_clips=True)
    sign = pd.DataFrame([{"mean_oom_raw": np.mean(before), "mean_oom_systema": np.mean(after),
                          "mean_oom_negated_deltas": flipped.out_of_mouse_de_rho.mean(),
                          "ntc_max_abs_delta": np.max(np.abs(delta[ntc])),
                          "edited_center_nonzero": int(np.count_nonzero(np.linalg.norm(delta[~ntc], axis=1))),
                          "edited_centers": int((~ntc).sum()), "raw_target_lfc_l2": np.linalg.norm(raw[high]),
                          "systema_target_lfc_l2": np.linalg.norm(residual[high]),
                          "mean_per_locus_raw_vs_systema": np.mean([rho(raw[k], residual[k]) for k in high]),
                          "oom_sign_flip_after_centering": np.mean([rho(-residual[k, b[k]], y[k, b[k]]) for k in high]),
                          "n_negative_means_clipped_native": np.count_nonzero(clipped_native[high]),
                          "n_negative_means_clipped_negated": np.count_nonzero(clipped_negated[high]),
                          "n_oom_genes_clipped_native": np.count_nonzero(np.take_along_axis(clipped_native[high], b[high], axis=1)),
                          "n_oom_genes_clipped_negated": np.count_nonzero(np.take_along_axis(clipped_negated[high], b[high], axis=1))}])
    sign.to_csv(OUT / "concert_sign.csv", index=False)
    print(sign.to_string(index=False), flush=True)


def shuffled_profiles(panel, centers, profiles, lr):
    """Relabel signed downstream shifts once per locus, preserving each center's CP10k amplitude."""
    wt = profiles["wildtype"].expm1().numpy().astype(np.float64)
    tcis = profiles["tcis"].expm1().numpy().astype(np.float64)
    guide = panel.guides[centers]
    shuffled = wt.copy()
    rng = np.random.default_rng(51089)
    moved = total = 0.
    for locus in np.unique(guide):
        if locus == "non_targeting_control":
            continue
        rows = np.flatnonzero(guide == locus)
        old = panel.genes.tolist().index(locus)
        base = wt[rows]
        changes = tcis[rows] - base
        # Remove round-trip differences on unchanged float32 log profiles.
        unchanged = np.abs(changes) <= 3e-7 * np.maximum(base, 1.)
        changes[unchanged] = 0.
        changes[:, old] = 0.
        native = np.flatnonzero(np.any(changes != 0, axis=0))
        available = np.ones(len(panel.genes), dtype=bool)
        available[np.r_[native, old]] = False
        min_change = changes[:, native].min(0)
        for j in native[np.argsort(min_change, kind="stable")]:
            change = changes[:, j]
            candidate = np.flatnonzero(available & (lr == lr[j]) & (base + change[:, None] >= 0.).all(0))
            if len(candidate):
                distance = np.square(np.log1p(base[:, candidate]) - np.log1p(base[:, j, None])).mean(0)
                closest = candidate[np.argsort(distance, kind="stable")[:24]]
                to = rng.choice(closest)
                available[to] = False
            else:
                to = j
            amplitude = float(np.square(change).sum())
            moved += amplitude if to != j else 0.
            total += amplitude
            shuffled[rows, to] += change
        shuffled[rows, old] = tcis[rows, old]
    np.testing.assert_allclose(np.linalg.norm(shuffled - wt, axis=1), np.linalg.norm(tcis - wt, axis=1),
                               atol=2e-4, rtol=1e-6)
    assert np.all(shuffled >= 0.)
    return np.log1p(shuffled).astype(np.float32), moved / total


def audit_shuffle():
    import torch
    import json
    from threadpoolctl import threadpool_limits
    from src.spac_indomain_fixes import ARCHIVE, Neighborhood, load_checkpoint
    from src.spac_indomain import SpacPanel
    from src.spac_indomain_cis import apply_cis
    from src.spac_indomain_jacobian import feature_masks
    from src.predict_spac_indomain import sender_profiles

    start = perf_counter()
    torch.set_num_threads(6)
    OUT.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), threadpool_limits(limits=6, user_api="blas"):
        panel = SpacPanel(ROOT, MOUSE, "cpu", training=False)
        test = panel.mice[panel.centers] == MOUSE
        centers, controls = panel.centers[test], panel.controls[test]
        original = panel.source_rows[centers]
        masks = feature_masks(panel.genes)
        profiles = sender_profiles(panel, centers, controls, torch.from_numpy(masks["lr_mask"]))
        profiles["tcis"], _ = apply_cis(panel, centers, profiles, pd.read_csv(ABLATION / "t10_cis_edges.csv"),
                                          pd.read_csv(ABLATION / "t10_cis_training_support.csv"))
        altered, moved = shuffled_profiles(panel, centers, profiles, masks["lr_mask"])
        print(f"Matched profiles ready, {moved:.4f} of squared downstream magnitude moved", flush=True)
        control = torch.from_numpy(altered)
        neighbors = panel.neighbors[centers]
        keep = (neighbors >= 0) & panel.negative[np.maximum(neighbors, 0)]
        sizes = keep.sum(axis=1)
        groups = np.repeat(np.arange(len(centers)), sizes)
        context = Neighborhood(panel, neighbors[keep], panel.negative, centers[groups])
        seals = json.loads((ENGAGING / "results_import_audit.json").read_text())["runs"]
        summary, timing = [], []
        with np.load(ROOT / "scoring_contract.npz") as contract:
            for kind in MODELS:
                tick = perf_counter()
                model, _ = load_checkpoint(panel, ARCHIVE / MOUSE / kind, kind, ROOT, seals)
                batch_size = 24 if kind == "cellina_gat" else 96
                total = np.zeros((len(centers), len(panel.genes)), dtype=np.float64)
                for first in range(0, len(groups), batch_size):
                    rows = np.arange(first, min(first + batch_size, len(groups)))
                    g = groups[rows]
                    if torch.equal(control[g], profiles["wildtype"][g]):
                        continue
                    roots = context.roots[rows]
                    scale = torch.from_numpy(10000 / panel.full_library[roots])[:, None]
                    encode = context.native_inputs(model, rows)
                    basal, altered = [model.decode(encode(p[g]), panel.library[roots], deterministic=True)["px_rate"] * scale
                                      for p in (profiles["wildtype"], control)]
                    np.add.at(total, g, (altered - basal).numpy())
                result = score(contract, original, panel.genes, (total / sizes[:, None]).astype(np.float32), "delta")
                summary.append(result.assign(model=kind, intervention="magnitude_matched_random_gene"))
                timing.append({"model": kind, "seconds": perf_counter() - tick})
                print(kind, result.out_of_mouse_de_rho.mean(), flush=True)
        shuffled = pd.concat(summary, ignore_index=True)
        shuffled.to_csv(OUT / "t10_matched_shuffle.csv", index=False)
        metric = "out_of_mouse_de_rho"
        ladder = pd.read_csv(ABLATION / "spac_indomain_ablation_ladder.csv")
        native = ladder.loc[ladder.heldout_mouse.eq(MOUSE) & ladder.model.isin(MODELS)
                            & ladder.intervention.isin(("hard_zero", "tcis"))]
        by_locus = native.pivot(index=["model", "locus"], columns="intervention", values=metric)
        by_locus["relabeled"] = shuffled.set_index(["model", "locus"])[metric]
        assert by_locus.relabeled.notna().all()
        by_locus = by_locus.reset_index().merge(pd.read_csv(ROOT / "target_strata.csv")[["locus", "target_tested"]],
                                               on="locus", validate="many_to_one")
        by_locus["native_minus_hard_zero"] = by_locus.tcis - by_locus.hard_zero
        by_locus["relabeled_minus_hard_zero"] = by_locus.relabeled - by_locus.hard_zero
        by_locus["native_minus_relabeled"] = by_locus.tcis - by_locus.relabeled
        by_locus.groupby(["model", "target_tested"]).agg(
            n=("locus", "size"), **{name: (name, "mean") for name in ("hard_zero", "relabeled", "tcis",
                       "native_minus_hard_zero", "relabeled_minus_hard_zero", "native_minus_relabeled")}
        ).to_csv(OUT / "t10_matched_shuffle_by_detection.csv")
        (OUT / "t10_matched_shuffle_audit.json").write_text(json.dumps({"seed": 51089, "seeds": 1,
            "fraction_squared_downstream_magnitude_relocated": moved, "magnitude_units": "sender linear CP10k L2, exact per center",
            "fixed": "target dose, within-locus gene relabeling, LR membership, sign, NTC, case ring",
            "candidate": "24 closest feasible assignments by basal log1p expression, training mask unchanged",
            "model_timing": timing, "total_seconds": perf_counter() - start}, indent=2) + "\n")
        print(f"Shuffle relocated {100 * moved:.2f}% of downstream squared magnitude; {perf_counter()-start:.1f}s", flush=True)


def audit_concert_checkpoint():
    import hashlib
    import json
    import tarfile
    import torch
    from src.spac_indomain import SpacPanel, file_sha
    from src.spac_indomain_concert import native_model, predict_receivers, rings

    start = perf_counter()
    torch.set_num_threads(5)
    folder = ENGAGING / "imported_full_results/spac-concert/results/training" / MOUSE / "concert"
    audit = json.loads((folder / "audit.json").read_text())
    assert file_sha(folder / "best.pt") == audit["checkpoint_sha256"]
    with tarfile.open(ENGAGING / "spac_mit_concert_code.tar.gz") as bundle:
        for name in ("external/CONCERT/models/concert_benchmark/concert_spac.py", "src/spac_indomain_concert.py"):
            shipped = bundle.extractfile(name).read()
            assert Path(name).read_bytes().replace(b"\r\n", b"\n") == shipped
            if name.endswith("/concert_spac.py"):
                assert hashlib.sha256(shipped).hexdigest() == audit["upstream_sha256"]
    panel = SpacPanel(ROOT, MOUSE, "cpu", training=False)
    with h5py.File(ROOT / "panel_input.h5ad") as source:
        xy = source["obsm/spatial"][:]
    test = panel.mice[panel.centers] == MOUSE
    train, controls = panel.centers[~test], panel.controls[~test]
    rng = np.random.default_rng(42)
    selected = controls[np.arange(len(controls)), rng.integers(controls.shape[1], size=len(controls))]
    index = pd.Index(sorted(set(panel.guides[panel.centers]) - {"non_targeting_control"}))
    n_rows = len(train) + len(rings(panel, train)[0]) + len(rings(panel, selected)[0])
    attributes = np.zeros((n_rows, 2), dtype=np.int64)
    attributes[:len(train), 1] = index.get_indexer(panel.guides[train]) + 1
    assert n_rows == audit["n_training_ring_contexts"]
    model = native_model(attributes, len(panel.genes), len(index) + 1, "cpu")
    model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    centers, replay = predict_receivers(model, panel, xy, test, index)
    with np.load(folder / "ring_predictions.npz") as archive:
        np.testing.assert_array_equal(centers, archive["centers"])
        np.testing.assert_array_equal(panel.genes, archive["genes"])
        saved = archive["predictions"]
    ntc = panel.guides[panel.centers[test]] == "non_targeting_control"
    keep = (np.abs(saved) > .001) & (np.abs(replay) > .001)
    row = {"cpu_archived_directed_delta_correlation": float(np.corrcoef(replay.ravel(), saved.ravel())[0, 1]),
           "sign_agreement_abs_delta_above_0p001": float(np.mean(np.sign(replay[keep]) == np.sign(saved[keep]))),
           "n_sign_entries": int(keep.sum()), "n_centers": len(centers), "ntc_max_abs": float(np.max(np.abs(replay[ntc]))),
           "cpu_seconds": perf_counter() - start}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "concert_checkpoint_replay.json").write_text(json.dumps(row, indent=2) + "\n")
    print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = {"scores": audit_scoring, "shuffle": audit_shuffle, "concert": audit_concert_checkpoint}
    parser.add_argument("mode", choices=modes)
    modes[parser.parse_args().mode]()
