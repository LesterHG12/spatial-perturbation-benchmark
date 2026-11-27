"""Count actual center losses under each unchanged or calibrated matching guard."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from src.trans_pools import single_target_labels


def main():
    with h5py.File("data/processed/hippo_curated.h5ad","r") as handle:
        obs = ad.io.read_elem(handle["obs"])
        xy = handle["obsm/spatial"][:]
        graph = ad.io.read_elem(handle["obsp/knn_15"])
        guides = ad.io.read_elem(handle["obsm/guide_counts"])
        loci = ad.io.read_elem(handle["uns/guide_loci"]).astype(str)
    labels,n_targeting = single_target_labels(guides,loci)
    infected = (obs.guide_umi_count.to_numpy()>0)|obs.is_perturbed.to_numpy()
    eligible = obs.analysis_eligible.to_numpy()
    sections,types = obs.section_id.astype(str).to_numpy(),obs.cell_type.astype(str).to_numpy()
    distance = np.full(len(obs),np.inf)
    for section in np.unique(sections):
        local = np.flatnonzero(sections==section)
        edited = local[infected[local]]
        distance[local] = cKDTree(xy[edited]).query(xy[local])[0]
    contaminated_ring = np.asarray(graph @ infected.astype(int)).ravel()
    clean_count = np.asarray(graph @ ((~infected)&eligible).astype(int)).ravel()
    pools = {}
    for section in np.unique(sections):
        for subtype in np.unique(types):
            selected = np.flatnonzero((sections==section)&(types==subtype)&~infected&eligible)
            if len(selected):
                pools[(section,subtype)] = selected,cKDTree(xy[selected])
    rows = []
    for locus in loci:
        cases = np.flatnonzero((labels==locus)&eligible)
        counters = dict(n_single_target_centers=len(cases),n_annulus_ge10=0,n_annulus_and_30um_ge10=0,
            n_annulus_30um_guide_free_control_ring_ge10=0,n_final_all_receiver_centers=0,n_80um_same_targeting_cohort=0)
        for cell in cases:
            entry = pools.get((sections[cell],types[cell]))
            if entry is None:
                continue
            selected,tree = entry
            local = selected[np.asarray(tree.query_ball_point(xy[cell],250.0),int)]
            distances = np.linalg.norm(xy[local]-xy[cell],axis=1)
            local = local[(distances>=100)&(distances<=250)]
            counters["n_annulus_ge10"] += int(len(local)>=10)
            near = local[distance[local]>30]
            counters["n_annulus_and_30um_ge10"] += int(len(near)>=10)
            strict = near[contaminated_ring[near]==0]
            counters["n_annulus_30um_guide_free_control_ring_ge10"] += int(len(strict)>=10)
            counters["n_final_all_receiver_centers"] += int(len(strict)>=10 and clean_count[cell]>=5)
            old = local[(distance[local]>80)&(contaminated_ring[local]==0)]
            counters["n_80um_same_targeting_cohort"] += int(len(old)>=10 and clean_count[cell]>=5)
        rows.append({"locus":str(locus),**counters})
    table = pd.DataFrame(rows)
    actual = pd.read_csv("outputs/t02_receiver_pool_counts.csv").query("receiver_pool == 'All'").groupby("locus").n_centers.sum()
    assert (table.set_index("locus").n_final_all_receiver_centers.sort_index()==actual.sort_index()).all()
    table.to_csv("outputs/t02_center_retention_diagnostics.csv",index=False)
    print(table.to_string(index=False))


if __name__=="__main__":
    main()
