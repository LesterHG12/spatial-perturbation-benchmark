"""Calibrated T03: unequal counts, receiver pools and guarded spatial sensitivity."""
import gc
import hashlib
import json
from pathlib import Path
from collections import Counter

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import stats
import yaml

from src.ceiling_data import PoolData, guarded_spatial_blocks
from src.cis_qc import bh_adjust
from src.reliability import (spearman, weighted_correlation, feasible_partitions,
    ash_normal_mixture, spearman_brown, unequal_full_reliability, calibrated_high)
from src.trans_pools import RECEIVER_POOLS, receiver_pool_mask, systema


def metric_row(data, g, raw1, raw2, y1, y2, log1, log2, panels, weights, significant, hvgs):
    panel, sig = panels[g], significant[g]
    if len(panel) < 3:
        return {"spearman_raw":np.nan,"spearman_systema_residual":np.nan,"spearman_top200":np.nan,
                "spearman_de_weighted":np.nan,"pearson_top200":np.nan,"spearman_top2000_hvg":np.nan,
                "directional_sign_precision_fdr05":np.nan,"spearman_legacy_meanlog_raw":np.nan}
    return {"spearman_raw":spearman(raw1[g],raw2[g]),
            "spearman_systema_residual":spearman(y1[g],y2[g]),
            "spearman_top200":spearman(y1[g,panel],y2[g,panel]),
            "spearman_de_weighted":spearman(y1[g,panel],y2[g,panel],weights[g]),
            "pearson_top200":weighted_correlation(y1[g,panel],y2[g,panel]),
            "spearman_top2000_hvg":spearman(y1[g,hvgs],y2[g,hvgs]),
            "directional_sign_precision_fdr05":float(np.mean(np.sign(y1[g,sig]) == np.sign(y2[g,sig]))) if sig.any() else np.nan,
            "spearman_legacy_meanlog_raw":spearman(log1[g],log2[g])}


def estimate(data, targets, ntc, hvgs, genes, partitions, n_bootstrap=50, sensitivity=False):
    """Each bootstrap replicate averages all feasible partitions after correction."""
    reference, panels_log, split_log, boot_log, partition_boot = [], [], [], [], []
    prepared = []
    for pid,(a,b) in enumerate(partitions):
        a,b = np.asarray(a,int),np.asarray(b,int)
        # Use the larger half for discovery, chosen by counts without expression.
        if data.n_centers[a].sum() < data.n_centers[b].sum():
            a,b = b,a
        raw1,n1,log1,v1,neff = data.aggregate(a,True)
        raw2,n2,log2 = data.aggregate(b)
        family = targets[(n1[targets]>0)&(n2[targets]>0)]
        if not sensitivity:
            assert len(family)==len(targets) and n1[ntc]>0 and n2[ntc]>0
        if len(family)<2 or n1[ntc]==0 or n2[ntc]==0:
            continue
        y1,y2 = systema(raw1,family,ntc),systema(raw2,family,ntc)
        variance = v1 + v1[family].sum(axis=0)/len(family)**2
        variance[family] -= 2*v1[family]/len(family)
        score = y1/np.sqrt(np.maximum(variance,1e-16))
        panels,weights,significant = {},{},{}
        for g in family:
            eligible = np.flatnonzero(np.isfinite(score[g]) & (np.abs(y1[g])>0))
            panel = eligible[np.argsort(-np.abs(score[g,eligible]),kind="stable")[:200]]
            panels[g],weights[g] = panel,np.maximum(np.abs(score[g,panel]),1e-8)
            pvalues = 2*stats.t.sf(np.abs(score[g]),df=max(neff[g]-1,1))
            pvalues[~np.isfinite(pvalues)] = 1
            significant[g] = bh_adjust(pvalues)<0.05
            panels_log.append({"analysis_scope":"spatial_mouse2_sensitivity" if sensitivity else "animal_disjoint",
                "receiver_pool":data.pool,"partition_id":pid,"locus":data.loci[g],
                "discovery_groups":";".join(data.group_names[a]),"n_panel_genes":len(panel),
                "genes":";".join(genes[panel]),"gene_weights":json.dumps(weights[g].tolist()),
                "centroid_loci":";".join(data.loci[family])})
            metrics = metric_row(data,g,raw1,raw2,y1,y2,log1,log2,panels,weights,significant,hvgs)
            r = metrics["spearman_de_weighted"]
            reference.append({"receiver_pool":data.pool,"partition_id":pid,"locus":data.loci[g],**metrics,
                 "n_A":int(n1[g]),"n_B":int(n2[g]),"p":float(n1[g]/(n1[g]+n2[g])),"rho_split":r,
                 "rho_full":float(unequal_full_reliability(r,n1[g],n2[g])),
                 "centroid_loci":";".join(data.loci[family])})
        prepared.append((pid,a,b,family,panels,weights))
    rng = np.random.default_rng(42)

    def draw(available):
        if sensitivity:
            return rng.choice(available,size=len(available),replace=True)
        mice = np.unique(data.group_mouse[available])
        result = []
        for mouse in rng.choice(mice,size=len(mice),replace=True):
            local = available[data.group_mouse[available]==mouse]
            result.extend(rng.choice(local,size=len(local),replace=True).tolist())
        return np.array(result,int)

    for bootstrap_id in range(n_bootstrap if prepared else 0):
        records = []
        for pid,a,b,family,panels,weights in prepared:
            for attempt in range(5000):
                i1,i2 = draw(a),draw(b)
                n1,n2 = data.n_centers[i1].sum(axis=0),data.n_centers[i2].sum(axis=0)
                required = np.r_[family,ntc]
                if (n1[required]>0).all() and (n2[required]>0).all():
                    break
            else:
                raise AssertionError("No locus-complete whole-block bootstrap after 5000 attempts")
            raw1,n1,_ = data.aggregate(i1)
            raw2,n2,_ = data.aggregate(i2)
            y1,y2 = systema(raw1,family,ntc),systema(raw2,family,ntc)
            assert set(i1).isdisjoint(i2)
            mouse_overlap = len(set(data.group_mouse[i1]) & set(data.group_mouse[i2]))
            assert sensitivity or mouse_overlap==0
            for g in family:
                panel = panels[g]
                r = spearman(y1[g,panel],y2[g,panel],weights[g])
                records.append({"bootstrap_id":bootstrap_id,"partition_id":pid,"receiver_pool":data.pool,
                    "locus":data.loci[g],"rho_split":r,"spearman_de_weighted":r,
                    "n_A":int(n1[g]),"n_B":int(n2[g]),"rho_full":float(unequal_full_reliability(r,n1[g],n2[g]))})
            split_log.append({"bootstrap_id":bootstrap_id,"partition_id":pid,"receiver_pool":data.pool,
                "analysis_scope":"spatial_mouse2_sensitivity" if sensitivity else "animal_disjoint",
                "half1_mice":";".join(sorted(set(data.group_mouse[i1]))),
                "half2_mice":";".join(sorted(set(data.group_mouse[i2]))),"mouse_overlap":mouse_overlap,
                "half1_groups":json.dumps(Counter(data.group_names[i1])),
                "half2_groups":json.dumps(Counter(data.group_names[i2]))})
        partition_boot.extend(records)
        frame = pd.DataFrame(records)
        for locus,group in frame.groupby("locus",sort=False):
            boot_log.append({"bootstrap_id":bootstrap_id,"receiver_pool":data.pool,"locus":locus,
                             "rho_split":float(group.rho_split.mean()),"spearman_de_weighted":float(group.rho_split.mean()),
                             "rho_full":float(group.rho_full.mean())})
        if (bootstrap_id+1)%10==0:
            print(f"T03 {data.pool}{' spatial sensitivity' if sensitivity else ''}: {bootstrap_id+1}/{n_bootstrap} block bootstrap replicates",flush=True)
    point,boot = pd.DataFrame(reference),pd.DataFrame(boot_log)
    results = []
    for g in targets:
        name = data.loci[g]
        base = {"locus":name,"receiver_pool":data.pool,"n_edited_cells":int((data.locus==g).sum()),
                "analysis_scope":"spatial_mouse2_sensitivity" if sensitivity else "animal_disjoint",
                "n_bootstrap_splits":0,"n_unique_animal_partitions":0,"status":"not_estimable"}
        if len(point) and name in set(point.locus):
            local = point[point.locus==name]
            samples = boot[boot.locus==name]
            assert len(samples)==n_bootstrap
            numeric = [c for c in local if c.startswith("spearman_") or c in ["pearson_top200","directional_sign_precision_fdr05","rho_split","rho_full"]]
            base.update(local[numeric].mean().to_dict())
            base.update({"n_bootstrap_splits":n_bootstrap,"n_unique_animal_partitions":len(local),"status":"estimable",
                "split_counts":json.dumps(local[["partition_id","n_A","n_B","p"]].to_dict("records")),
                "r12_ci_lower":float(samples.rho_split.quantile(0.025)),"r12_ci_upper":float(samples.rho_split.quantile(0.975)),
                "rho_full_ci_lower":float(samples.rho_full.quantile(0.025)),"rho_full_ci_upper":float(samples.rho_full.quantile(0.975)),
                "fisher_z_observed":float(np.arctanh(np.clip(base["rho_split"],-1+1e-6,1-1e-6))),
                "fisher_z_bootstrap_se":float(max(np.arctanh(np.clip(samples.rho_split,-1+1e-6,1-1e-6)).std(ddof=1),1e-6)),
                "r_ceil_full":float(np.sqrt(base["rho_full"]))})
        results.append(base)
    table = pd.DataFrame(results)
    if "rho_split" not in table:
        for column in ["rho_split","rho_full","spearman_de_weighted","ash_r12","r_ceil_full","spearman_raw","spearman_systema_residual"]:
            table[column] = np.nan
    good = table.status.eq("estimable") & np.isfinite(table.rho_split)
    ash_audit = {"status":"not_estimable"}
    table["ash_r12"] = np.nan
    if good.any():
        posterior,ash_audit = ash_normal_mixture(table.loc[good,"fisher_z_observed"],table.loc[good,"fisher_z_bootstrap_se"])
        table.loc[good,"ash_r12"] = np.tanh(posterior)
    table["legacy_ash_reliability_tier"] = np.where(table.ash_r12>=0.25,"high","noise_limited")
    _,table["ash_r_ceil_full_equal_split"] = spearman_brown(table.ash_r12)
    table["point_rule_satisfied"] = good & calibrated_high(table.rho_split,table.rho_full)
    high = table.point_rule_satisfied & (not sensitivity)
    table["reliability_tier"] = "sensitivity_only" if sensitivity else np.where(high,"high","noise_limited")
    table["ash_reliability_tier"] = table.reliability_tier  # compatibility alias; no longer an ASH gate
    table["tier"] = "Spatial-Sensitivity-Only" if sensitivity else np.where(high,"High-Reproducibility","Noise-Limited")
    table["graph"] = "knn_15"
    return table,point,pd.DataFrame(boot_log),pd.DataFrame(partition_boot),pd.DataFrame(split_log),pd.DataFrame(panels_log),ash_audit


def plot_results(table):
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    position = np.arange(len(table))
    axes[0].plot(position,table.rho_split,"o",label="Observed split correlation")
    axes[0].plot(position,table.rho_full,"s",label="Count-adjusted full reliability")
    axes[0].axhline(0.25,color="gray",linestyle="--",linewidth=1)
    axes[0].set_xticks(position,table.locus,rotation=70,ha="right")
    axes[0].set_ylabel("DE-weighted correlation / full reliability")
    axes[0].legend(fontsize=8)
    colors = np.where(table.reliability_tier=="high","tab:orange","tab:blue")
    axes[1].scatter(table.n_edited_cells,table.r_ceil_full,c=colors)
    from adjustText import adjust_text
    labels = [axes[1].text(row.n_edited_cells,row.r_ceil_full,row.locus,fontsize=7) for _,row in table.iterrows() if np.isfinite(row.r_ceil_full)]
    axes[1].set_xlabel("Matched centers in the reported receiver pool")
    axes[1].set_ylabel("Correlation ceiling sqrt(full reliability)")
    axes[1].set_ylim(-0.02,1.05)
    adjust_text(labels,ax=axes[1],arrowprops={"arrowstyle":"-","color":"gray","lw":0.4},time_lim=2)
    fig.savefig("outputs/fig1a_split_half_ceiling.pdf")
    fig.savefig("outputs/fig1a_split_half_ceiling.png",dpi=200)
    plt.close(fig)


def main():
    from verify_pipeline_contracts import assert_t02_cis_qc
    assert_t02_cis_qc("outputs")
    t02 = json.loads(Path("outputs/t02_ground_truth_audit.json").read_text())
    assert t02["status"]=="passed" and t02["trans_control_exclusion_um"]==30.0
    spec = yaml.safe_load(Path("experiment_spec.yaml").read_text())
    settings = spec["phase_1_ground_truth"]["reproducibility_ceiling"]
    with h5py.File("data/processed/hippo_curated.h5ad","r") as curated:
        obs = ad.io.read_elem(curated["obs"])
        var = ad.io.read_elem(curated["var"])
        xy = curated["obsm/spatial"][:]
        graph = ad.io.read_elem(curated["obsp/knn_15"])
    hvgs,genes = np.flatnonzero(var.highly_variable.to_numpy()),var.index.to_numpy().astype(str)
    tables,points,boots,partition_boots,splits,panels = [],[],[],[],[],[]
    pool_audits = {}
    with h5py.File("outputs/phase1_center_trans_profiles.h5","r") as source:
        loci = ad.io.read_elem(source["loci"]).astype(str)
        targets,ntc = np.flatnonzero(loci!="safe_harbour_ntc"),list(loci).index("safe_harbour_ntc")
        for pool in RECEIVER_POOLS:
            data = PoolData(source,pool,loci)
            animal_halves = feasible_partitions(data.mouse,data.locus,len(loci))
            partitions = [(np.flatnonzero(np.isin(data.group_mouse,a)),np.flatnonzero(np.isin(data.group_mouse,b))) for a,b in animal_halves]
            print(f"T03 {pool}: {len(data.centers)} centers; {len(partitions)} complete animal-disjoint partitions",flush=True)
            table,point,boot,pboot,split,panel,ash = estimate(data,targets,ntc,hvgs,genes,partitions)
            tables.append(table);points.append(point);boots.append(boot);partition_boots.append(pboot);splits.append(split);panels.append(panel)
            pool_audits[pool] = {"n_centers":len(data.centers),"feasible_animal_partitions":animal_halves,"ASH":ash}
            if pool=="All":
                m2 = np.flatnonzero(data.mouse=="GSM9659883")
                kept,groups,arms,spatial_audit = guarded_spatial_blocks(xy,data.centers[m2],data.controls[m2],graph,
                    receiver_pool_mask(obs,"All"),settings["spatial_mouse2_sensitivity"]["tile_core_um"],settings["spatial_mouse2_sensitivity"]["separation_um"])
                spatial_rows = m2[kept]
                center_block_table = pd.DataFrame({"cell_id":obs.index[data.centers[spatial_rows]],"block":groups,"half":arms,
                    "anatomical_region":obs.anatomical_region.astype(str).to_numpy()[data.centers[spatial_rows]],
                    "locus":loci[data.locus[spatial_rows]]})
                center_block_table.to_csv("outputs/t03_mouse2_spatial_blocks.csv",index=False)
                outside_counts = {str(loci[g]):int(((data.mouse!="GSM9659883")&(data.locus==g)).sum()) for g in targets}
            del data
            gc.collect()
        spatial = PoolData(source,"All",loci,rows=spatial_rows,groups=groups)
        spatial_halves = [(np.flatnonzero(np.isin(spatial.group_names,np.unique(groups[arms==0]))),
                           np.flatnonzero(np.isin(spatial.group_names,np.unique(groups[arms==1]))))] if len(groups) and len(np.unique(arms))==2 else []
        stable = estimate(spatial,targets,ntc,hvgs,genes,spatial_halves,sensitivity=True)
        spatial_table,spoint,sboot,spboot,ssplit,spanel,sash = stable
        spatial_table["n_animal_disjoint_centers_outside_mouse2"] = spatial_table.locus.map(outside_counts)
        spatial_table["outside_mouse2_le3"] = spatial_table.n_animal_disjoint_centers_outside_mouse2<=3
        spatial_table.to_csv("outputs/t03_mouse2_spatial_sensitivity.csv",index=False)
        for name,frame in [("partition_metrics",spoint),("bootstrap_metrics",sboot),("partition_bootstrap_metrics",spboot),("split_manifest",ssplit)]:
            frame.to_csv(f"outputs/t03_mouse2_spatial_{name}.csv",index=False)
        spatial_audit.update({"gating":False,"anatomical_blocks":center_block_table.groupby("block").anatomical_region.apply(lambda v:sorted(set(v))).to_dict(),
            "centroid_policy":"common observed targeting loci in both spatial halves; non-gating sensitivity only; absent loci never zero-imputed","ASH":sash})
    by_pool = pd.concat(tables,ignore_index=True)
    by_pool.to_csv("outputs/phase1_split_half_ceiling_by_pool.csv",index=False)
    chosen = []
    for name in loci[targets]:
        candidates = by_pool[(by_pool.locus==name)&(by_pool.reliability_tier=="high")]
        selected = candidates.sort_values("rho_full",ascending=False,kind="stable").iloc[0] if len(candidates) else by_pool[(by_pool.locus==name)&(by_pool.receiver_pool=="All")].iloc[0]
        row = selected.to_dict()
        all_row = by_pool[(by_pool.locus==name)&(by_pool.receiver_pool=="All")].iloc[0]
        row.update({"all_neighbor_n_centers":int(all_row.n_edited_cells),"all_neighbor_rho_split":all_row.rho_split,"all_neighbor_rho_full":all_row.rho_full})
        chosen.append(row)
    table = pd.DataFrame(chosen)
    table.to_csv("outputs/phase1_split_half_ceiling.csv",index=False)
    table.to_parquet("data/processed/ceiling_metrics.parquet",index=False)
    for name,frames in [("independent_partition_metrics",points),("bootstrap_metrics",boots),("partition_bootstrap_metrics",partition_boots),("split_manifest",splits),("discovery_gene_panels",panels)]:
        pd.concat(frames,ignore_index=True).to_csv(f"outputs/t03_{name}.csv",index=False)
    high = table[table.reliability_tier=="high"]
    manifest = {"gate_version":"30um_unequal_full_reliability_v2","high_loci":high.locus.tolist(),"all_loci":table.locus.tolist(),
        "primary_evaluation":high[["locus","receiver_pool","rho_split","rho_full","r_ceil_full"]].to_dict("records"),
        "normalization_denominator":"r_ceil_full=sqrt(rho_full); use the verified receiver pool for each locus",
        "ground_truth_path":"data/processed/ground_truth_trans_lineages.parquet",
        "prediction_units":"pooled linear-normalized log2FC with identical receiver/control aggregation; legacy mean-log differences are separate diagnostics",
        "supplementary_policy":"report all 17 loci with tiers and non-estimability; SPAC-seq replication remains required at T13",
        "selection_limit":"user-calibrated union across three receiver pools; not a multiplicity-adjusted discovery claim"}
    Path("outputs/primary_evaluation_loci.json").write_text(json.dumps(manifest,indent=2)+"\n")
    lock = json.loads(Path("outputs/t03_observational_split_lock.json").read_text())
    for path,expected in lock["sha256"].items():
        with open(path,"rb") as stream:
            actual = hashlib.file_digest(stream,"sha256").hexdigest()
        assert actual==expected,f"Observational split or fitted denoiser changed: {path}"
    report = {"task":"T03","status":"passed" if len(high)>=3 else "failed_reproducibility_gate",
        "gate_version":manifest["gate_version"],"n_high_reproducibility_loci":len(high),"required_high_reproducibility_loci":3,
        "primary_graph":"knn_15","n_matched_centers_including_ntc":pool_audits["All"]["n_centers"],
        "n_targeting_centers":int(table.all_neighbor_n_centers.sum()),
        "n_ntc_centers":pool_audits["All"]["n_centers"]-int(table.all_neighbor_n_centers.sum()),
        "feasible_animal_partitions":pool_audits["All"]["feasible_animal_partitions"],"receiver_pools":pool_audits,
        "n_bootstrap_resamples":50,"bootstrap_unit":"whole animal, then whole section within animal; each replicate averages all feasible partition estimates",
        "independent_replication_limit":"three accession/animal blocks, four sections; bootstrap resamples are not additional independent biological replicates",
        "rho_full_formula":settings["rho_full_formula"],"negative_policy":settings["rho_full_negative_policy"],
        "gate":"same animal-disjoint receiver pool rho_full>=0.25 AND rho_split>0.08; any of All/Neuronal/Glial",
        "effect_units":settings["primary_effect_units"],"selection_limit":manifest["selection_limit"],
        "centering":"NTC subtraction and equal-locus Systema centroid independently within each half; all 17 targeting loci present in each gating partition",
        "discovery_panels":"Top-200 absolute discovery-half LFC / delta-method working SE; no evaluation-half gene selection; working SE does not model ring overlap",
        "ASH_policy":"normal-mixture Fisher-z diagnostic only; block-bootstrap SD, never divided by sqrt(50); shared-centroid dependence not explicitly modeled",
        "spatial_mouse2_sensitivity":spatial_audit,"observational_split_sha256_unchanged":lock["sha256"],"GPU_provisioned":False,
        "calibration_provenance":"explicit user update after inspecting the previous results; previous artifacts archived under outputs/history/t03_radius80_ash_gate_v1"}
    for path in ["outputs/t03_ceiling_audit.json","logs/t03_ceiling_audit.json"]:
        Path(path).write_text(json.dumps(report,indent=2)+"\n")
    plot_results(table)
    print(table[["locus","receiver_pool","n_edited_cells","rho_split","rho_full","rho_full_ci_lower","rho_full_ci_upper","ash_r12","reliability_tier"]].to_string(index=False),flush=True)
    print(f"Phase 1 calibrated gate: {len(high)}/17 high; need >=3. No GPU provisioned.",flush=True)
    assert len(high)>=3,f"STOP GATE: only {len(high)} high loci under the revised rule"
