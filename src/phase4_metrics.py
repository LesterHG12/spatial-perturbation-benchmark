"""Freeze independent discovery panels and score the common Mouse 2 benchmark."""
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd

from src.ceiling_data import PoolData
from src.prepare_t11_inputs import MOUSE
from src.reliability import spearman
from src.trans_pools import RECEIVER_POOLS, systema

OUT = Path("outputs/phase4_final")
MANIFEST = Path("outputs/primary_evaluation_loci.json")
PROFILES = Path("outputs/phase1_center_trans_profiles.h5")
METRICS = ("de_weighted_primary", "all_gene_systema_rho", "out_of_mouse_de_rho")


def freeze_panels():
    OUT.mkdir(exist_ok=True, parents=True)
    with h5py.File("data/processed/phase2_input.h5", "r") as f:
        obs = ad.io.read_elem(f["obs"])
        genes = ad.io.read_elem(f["genes_all"]).astype(str)
        mice = obs.mouse_id.astype(str).to_numpy()
        clean = (obs.is_clean_control & obs.analysis_eligible).to_numpy() & (mice != MOUSE)
        assert clean.sum() == 96300 and not obs.is_targeting_guide.to_numpy()[clean].any()
        mask = np.zeros(len(genes), bool)
        counts = ad.io.sparse_dataset(f["counts_all"])
        for start in range(0, len(obs), 4096):
            block = counts[start:start + 4096][clean[start:start + 4096]]
            mask[np.unique(block.indices[block.data > 0])] = True
    rows, packet = [], {"genes": genes, "expressed": mask}
    with h5py.File(PROFILES, "r") as f:
        np.testing.assert_array_equal(genes, ad.io.read_elem(f["genes"]).astype(str))
        loci = ad.io.read_elem(f["loci"]).astype(str)
        ntc = int(np.flatnonzero(loci == "safe_harbour_ntc")[0])
        targets = np.flatnonzero(np.arange(len(loci)) != ntc)
        for pool in RECEIVER_POOLS:
            data = PoolData(f, pool, loci)
            discovery = np.flatnonzero(data.group_mouse != MOUSE)
            evaluation = np.flatnonzero(data.group_mouse == MOUSE)
            assert set(data.group_mouse[discovery]) == {"GSM8449354", "GSM9659884"}
            raw, n, _, v, _ = data.aggregate(discovery, True)
            assert (n > 0).all()
            residual = systema(raw, targets, ntc)
            variance = v + v[targets].sum(axis=0) / len(targets)**2
            variance[targets] -= 2 * v[targets] / len(targets)
            stat = np.abs(residual) / np.sqrt(np.maximum(variance, 1e-16))
            true, n_eval, _ = data.aggregate(evaluation)
            assert (n_eval > 0).all()
            packet[f"{pool}/truth"] = systema(true, targets, ntc)
            packet[f"{pool}/counts"] = n_eval
            for i in targets:
                eligible = np.flatnonzero(mask & np.isfinite(stat[i]) & (stat[i] > 0))
                ids = eligible[np.argsort(-stat[i, eligible], kind="stable")[:200]]
                assert len(ids) == 200
                packet[f"{pool}/{loci[i]}"] = ids
                rows.append({"receiver_pool": pool, "locus": loci[i], "n_discovery_centers": n[i],
                             "discovery_sections": ";".join(data.group_names[discovery]), "genes": ";".join(genes[ids])})
    np.savez_compressed(OUT / "scoring_packet.npz", loci=loci, **packet)
    pd.DataFrame(rows).to_csv(OUT / "out_of_mouse_de_panels.csv", index=False)
    print(f"Frozen {len(rows)} Mice 1/3 panels and {mask.sum():,} genes expressed in clean training cells.", flush=True)


class Scorer:
    def __init__(self):
        with np.load(OUT / "scoring_packet.npz", allow_pickle=False) as f:
            self.packet = {k: f[k] for k in f.files}
        self.genes = pd.Index(self.packet["genes"])
        self.loci = self.packet["loci"]
        self.ntc = int(np.flatnonzero(self.loci == "safe_harbour_ntc")[0])
        self.targets = np.flatnonzero(np.arange(len(self.loci)) != self.ntc)
        self.manifest = json.loads(MANIFEST.read_text())
        self.primary = {row["locus"]: row for row in self.manifest["primary_evaluation"]}
        self.ceiling = pd.read_csv("outputs/phase1_split_half_ceiling.csv").set_index("locus").r_ceil_full
        old = pd.read_csv("outputs/t03_discovery_gene_panels.csv")
        self.panels = {(pool, locus): [(self.genes.get_indexer(row.genes.split(";")), np.asarray(json.loads(row.gene_weights)))
                                      for row in group.itertuples()]
                       for (pool, locus), group in old.groupby(["receiver_pool", "locus"])}
        assert all((ids >= 0).all() for sets in self.panels.values() for ids, _ in sets)

    @staticmethod
    def rho(y, pred, weights=None):
        if np.ptp(pred) < 1e-12 or np.ptp(y) < 1e-12:
            return 0.
        return float(spearman(y, pred, weights))

    def score(self, raw, **identity):
        expressed = self.packet["expressed"]
        centered = {pool: systema(raw[pool], self.targets, self.ntc) for pool in RECEIVER_POOLS}
        rows = []
        for i in self.targets:
            locus = self.loci[i]
            settings = self.primary.get(locus)
            pool = settings["receiver_pool"] if settings else "All"
            y, pred = self.packet[f"{pool}/truth"][i], centered[pool][i]
            panels = self.panels[pool, locus]
            rho = np.mean([self.rho(y[ids], pred[ids], w) for ids, w in panels])
            outside = self.packet[f"{pool}/{locus}"]
            ceiling = settings["r_ceil_full"] if settings else self.ceiling.loc[locus]
            rows.append({**identity, "locus": locus, "receiver_pool": pool,
                         "scope": "primary_high" if settings else "supplementary",
                         "n_mouse2_centers": self.packet[f"{pool}/counts"][i],
                         "de_weighted_primary": rho,
                         "all_gene_systema_rho": self.rho(y[expressed], pred[expressed]),
                         "out_of_mouse_de_rho": self.rho(y[outside], pred[outside]),
                         "r_ceil_full": ceiling, "pct_ceiling_recovered": 100 * rho / ceiling,
                         "heldout_mouse": MOUSE})
        return rows


if __name__ == "__main__":
    freeze_panels()
