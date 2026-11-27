"""Pool strict SPAC-seq rings and estimate the animal-disjoint trans ceiling."""
import itertools
import json

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from src.prepare_spac_seq_raw import DESTINATION, NTC
from src.reliability import calibrated_high, unequal_full_reliability
from src.spac_replication import IMMUNE, OUT
from src.trans_pools import PSEUDOCOUNT, systema

POOLS = ("All", "Immune", "NonImmune")
BLOCK = 512
BOOTSTRAPS = 50


def ring_support(graph, centers, controls, receiver_mask):
    n_case = receiver_mask[graph[centers]].sum(1)
    n_control = receiver_mask[graph[controls]].sum(2)
    keep = (n_case >= 5) & (n_control >= 1).all(1)
    precision = 1 / (1 / n_case[keep] + (1 / n_control[keep]).sum(1) / 100.)
    return np.flatnonzero(keep), precision


def extract_rows(matrix, ids, library):
    # Work in increasing on-disk row order. Retain only rows used by a ring.
    blocks = []
    for section in np.unique(ids // 8192):
        start = int(section) * 8192
        stop = min(start + 8192, matrix.shape[0])
        a, b = np.searchsorted(ids, [start, stop])
        if b > a:
            block = matrix[start:stop][ids[a:b] - start].astype(np.float32)
            block.data *= np.repeat(10000. / library[ids[a:b]], np.diff(block.indptr)).astype(np.float32)
            blocks.append(block)
    result = sparse.vstack(blocks, format="csr")
    assert result.shape[0] == len(ids)
    return result


def ring_operator(graph, roots, ids, allowed):
    near = graph[roots]
    keep = allowed[near]
    count = keep.sum(1)
    assert (count > 0).all()
    receiver = np.searchsorted(ids, near[keep])
    np.testing.assert_array_equal(ids[receiver], near[keep])
    return sparse.csr_matrix((np.repeat(1. / count, count).astype(np.float32),
                             receiver, np.r_[0, np.cumsum(count)]), shape=(len(roots), len(ids)))


def accumulate(case, controls, y, loo, graph, mask, receiver_ids, expression, n_loci):
    result = np.zeros((5, n_loci, expression.shape[1]), dtype=np.float64)
    ordering = np.argsort(y, kind="stable")
    for offset in range(0, len(ordering), BLOCK):
        pick = ordering[offset:offset + BLOCK]
        roots = np.unique(np.r_[case[pick], controls[pick].ravel()])
        ring = ring_operator(graph, roots, receiver_ids, mask)
        case_at = np.searchsorted(roots, case[pick])
        control_at = np.searchsorted(roots, controls[pick])
        n = len(pick)
        average = sparse.csr_matrix((np.full(10 * n, .1, dtype=np.float32),
                                     (np.repeat(np.arange(n), 10), control_at.ravel())), shape=(n, len(roots)))
        a = ring[case_at] @ expression
        b = (average @ ring) @ expression
        labels, index = np.unique(y[pick], return_inverse=True)
        weighted = sparse.csr_matrix((loo[pick], (index, np.arange(n))), shape=(len(labels), n))
        for j, values in enumerate((a, b, a.multiply(a), b.multiply(b), a.multiply(b))):
            result[j, labels] += (weighted @ values).toarray()
    return result, np.bincount(y, loo, minlength=n_loci), np.bincount(y, loo**2, minlength=n_loci)


def collect():
    with np.load(OUT / "strict_matches.npz", allow_pickle=False) as f:
        centers, controls, graph, negative, library = (f[k] for k in ("centers", "controls", "graph", "negative", "library"))
    with h5py.File(DESTINATION, "r") as f:
        obs = ad.io.read_elem(f["obs"])
        genes = ad.io.read_elem(f["var"]).index.astype(str).to_numpy()
        matrix = ad.io.sparse_dataset(f["X"])
        mouse = obs.mouse_id.astype(str).to_numpy()[centers]
        labels = obs.guide_target.astype(str).to_numpy()[centers]
        lineage = obs.cell_type.astype(str).to_numpy()
        masks = (negative, negative & np.isin(lineage, sorted(IMMUNE)), negative & (lineage == "Non-immune cell"))
        payload = {}
        support = []
        mice = np.unique(mouse)
        for pool, mask in zip(POOLS, masks):
            rows, precision = ring_support(graph, centers, controls, mask)
            tab = pd.crosstab(labels[rows], mouse[rows]).reindex(columns=mice, fill_value=0)
            complete = tab.index[(tab > 0).all(axis=1)].to_numpy()
            usable = len(complete) > 1 and NTC in complete
            keep = np.isin(labels[rows], complete) if usable else np.zeros(len(rows), bool)
            payload[pool] = (rows[keep], precision[keep], complete, mask)
            for locus, counts in tab.iterrows():
                support.append({"receiver_pool": pool, "locus": locus, **counts.to_dict(),
                                "all_mice_estimable": bool(usable and locus in complete)})
            print(f"{pool}: {len(rows):,} strict centers; {len(complete) - 1 if usable else 0} complete target loci",
                  flush=True)
        pd.DataFrame(support).to_csv(OUT / "receiver_pool_support.csv", index=False)
        with h5py.File(OUT / "trans_moments.h5", "w") as output:
            ad.io.write_elem(output, "genes", genes)
            for mid in mice:
                needed = [local[mouse[local] == mid] for local, _, _, _ in payload.values()]
                common = np.unique(np.concatenate(needed))
                if not len(common):
                    continue
                roots = np.unique(np.r_[centers[common], controls[common].ravel()])
                near = graph[roots]
                receiver_ids = np.unique(near[negative[near]])
                expression = extract_rows(matrix, receiver_ids, library)
                print(f"{mid}: cached {len(receiver_ids):,} receiver expression rows", flush=True)
                for pool, (rows, precision, complete, mask) in payload.items():
                    local = mouse[rows] == mid
                    selected = rows[local]
                    if not len(selected):
                        continue
                    index = pd.Index(complete).get_indexer(labels[selected])
                    values, weights, squares = accumulate(centers[selected], controls[selected], index,
                                                          precision[local], graph, mask, receiver_ids,
                                                          expression, len(complete))
                    group = output.create_group(f"{pool}/{mid}")
                    ad.io.write_elem(group, "loci", complete.astype(str))
                    group.create_dataset("moments", data=values, compression="lzf")
                    group["weight"], group["weight_squared"] = weights, squares
                    group["n"] = np.bincount(index, minlength=len(complete))
                    print(f"{mid}/{pool}: pooled {len(selected):,} centers", flush=True)
                    del values
                del expression


def profile(moments, weights, square_weights, index, variance=False):
    w = weights[list(index)].sum(0)[:, None]
    assert (w > 0).all()
    if variance:
        a, b, aa, bb, ab = moments[list(index)].sum(0) / w
    else:
        a, b = moments[list(index), :2].sum(0) / w
    lfc = np.log2((a + PSEUDOCOUNT) / (b + PSEUDOCOUNT))
    if not variance:
        return lfc
    n_eff = w**2 / square_weights[list(index)].sum(0)[:, None]
    variance = np.maximum((np.maximum(aa - a**2, 0) / (a + PSEUDOCOUNT)**2
                           + np.maximum(bb - b**2, 0) / (b + PSEUDOCOUNT)**2
                           - 2 * (ab - a * b) / ((a + PSEUDOCOUNT) * (b + PSEUDOCOUNT))), 0)
    return lfc, variance / (np.maximum(n_eff - 1, 1) * np.log(2)**2)


def ranks(a, b, weights):
    from scipy.stats import rankdata
    a, b = rankdata(a, axis=1), rankdata(b, axis=1)
    a -= (a * weights).sum(1)[:, None]
    b -= (b * weights).sum(1)[:, None]
    denom = np.sqrt((weights * a**2).sum(1) * (weights * b**2).sum(1))
    return np.divide((weights * a * b).sum(1), denom, out=np.full(len(a), np.nan), where=denom > 0)


def estimate(group, genes, pool):
    animals = sorted(group)
    loci = ad.io.read_elem(group[animals[0]]["loci"]).astype(str)
    ntc = int(np.flatnonzero(loci == NTC)[0])
    family = np.flatnonzero(loci != NTC)
    moments = np.stack([group[a]["moments"][:] for a in animals])
    weight = np.stack([group[a]["weight"][:] for a in animals])
    weightsq = np.stack([group[a]["weight_squared"][:] for a in animals])
    count = np.stack([group[a]["n"][:] for a in animals])
    assert len(animals) == 3 and (count > 0).all()
    cached = {}
    for length in (1, 2):
        for ids in itertools.combinations_with_replacement(range(3), length):
            lfc, vari = profile(moments, weight, weightsq, ids, variance=True)
            cached[ids] = (systema(lfc, family, ntc), vari, count[list(ids)].sum(0))
    del moments
    rng = np.random.default_rng(42)
    points, boot_split, boot_full, panels = [], [], [], []
    for single in range(3):
        A, B = tuple(i for i in range(3) if i != single), (single,)
        if count[list(A)].sum() < count[list(B)].sum():
            A, B = B, A
        y, variance, n_a = cached[A]
        truth, _, n_b = cached[B]
        residual_v = variance[family] + variance[family].sum(0) / len(family)**2 - 2 * variance[family] / len(family)
        score = np.abs(y[family]) / np.sqrt(np.maximum(residual_v, 1e-16))
        ids = np.argsort(-score, axis=1, kind="stable")[:, :200]
        de_weights = np.maximum(np.take_along_axis(score, ids, axis=1), 1e-8)
        de_weights /= de_weights.sum(1, keepdims=True)
        pick = lambda array: np.take_along_axis(array[family], ids, axis=1)
        rho = ranks(pick(y), pick(truth), de_weights)
        rho_full = unequal_full_reliability(rho, n_a[family], n_b[family])
        for j, i in enumerate(family):
            points.append({"locus": loci[i], "receiver_pool": pool, "partition": single,
                           "discovery_mice": ";".join(animals[k] for k in A),
                           "replication_mice": ";".join(animals[k] for k in B),
                           "n_A": int(n_a[i]), "n_B": int(n_b[i]), "rho_split": rho[j], "rho_full": rho_full[j]})
            panels.append({"locus": loci[i], "receiver_pool": pool, "partition": single,
                           "discovery_mice": ";".join(animals[k] for k in A),
                           "replication_mice": ";".join(animals[k] for k in B),
                           "genes": ";".join(genes[ids[j]]), "weights": json.dumps(de_weights[j].tolist())})
        u, v = [], []
        resampled = {}
        for _ in range(BOOTSTRAPS):
            a = tuple(sorted(rng.choice(A, len(A))))
            b = tuple(sorted(rng.choice(B, len(B))))
            assert set(a).isdisjoint(b)
            if (a, b) not in resampled:
                ya, _, na = cached[a]
                yb, _, nb = cached[b]
                corr = ranks(pick(ya), pick(yb), de_weights)
                resampled[a, b] = (corr, unequal_full_reliability(corr, na[family], nb[family]))
            r, f = resampled[a, b]
            u.append(r)
            v.append(f)
        boot_split.append(u)
        boot_full.append(v)
    point = pd.DataFrame(points)
    table = point.groupby(["receiver_pool", "locus"], sort=False)[["rho_split", "rho_full"]].mean().reset_index()
    full_boot = np.mean(boot_full, axis=0)
    split_boot = np.mean(boot_split, axis=0)
    table["rho_full_ci_lower"], table["rho_full_ci_upper"] = np.quantile(full_boot, [.025, .975], axis=0)
    table["rho_split_ci_lower"], table["rho_split_ci_upper"] = np.quantile(split_boot, [.025, .975], axis=0)
    table["r_ceil_full"] = np.sqrt(table.rho_full)
    table["high"] = calibrated_high(table.rho_split, table.rho_full)
    table["n_centers"] = count[:, family].sum(0)
    return table, point, pd.DataFrame(panels)


def run():
    collect()
    tables, partition, panels = [], [], []
    with h5py.File(OUT / "trans_moments.h5", "r") as f:
        genes = ad.io.read_elem(f["genes"]).astype(str)
        for pool in POOLS:
            if pool in f:
                a, b, c = estimate(f[pool], genes, pool)
                tables.append(a)
                partition.append(b)
                panels.append(c)
                print(f"{pool}: {len(a)} estimated loci, {int(a.high.sum())} in the high tier", flush=True)
    if not tables:
        (OUT / "phase1_gate.json").write_text(json.dumps({"status": "no_complete_ntc_centering_family",
                                                          "passed": False, "high_loci": []}, indent=2))
        return
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(OUT / "split_half_ceiling.csv", index=False)
    pd.concat(partition).to_csv(OUT / "split_partitions.csv", index=False)
    pd.concat(panels).to_csv(OUT / "panels.csv", index=False)
    high = table[table.high].sort_values("rho_full", ascending=False).drop_duplicates("locus")
    report = {"passed": len(high) >= 3, "high_loci": high.locus.tolist(), "n_high_loci": len(high),
              "n_estimable_distinct_loci": int(table.locus.nunique()), "bootstraps": BOOTSTRAPS,
              "animal_splits": "Each one-mouse vs two-mouse partition; entire mice resampled within each arm",
              "centering_family": "All supported target loci and NTC having matched centers in all three mice, independently per pool",
              "thresholds": {"rho_full_min": .25, "rho_split_strict_min": .08, "min_high_loci": 3},
              "tier_interpretation": "Point-estimate gate across correlated loci and pools; not multiplicity-adjusted."}
    (OUT / "phase1_gate.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    high.to_csv(OUT / "primary_loci.csv", index=False)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    run()
