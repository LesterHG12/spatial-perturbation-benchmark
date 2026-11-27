"""Score empirical Oracle-Cis swaps against the same held-out Mouse 2 naive run."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="4"
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import anndata as ad,h5py,numpy as np,pandas as pd
from scipy.stats import wilcoxon
from src.ceiling_data import PoolData
from src.trans_pools import systema,RECEIVER_POOLS
from src.reliability import spearman
from src.phase3_runtime import ORACLE_METHODS
from src.phase3_naive_cache import pooled_log2fc


def correlation(a,b,w=None):
    if np.ptp(b)<1e-12:return 0.
    value=spearman(a,b,w);return float(value) if np.isfinite(value) else 0.


def main():
    manifest=json.loads(Path("outputs/primary_evaluation_loci.json").read_text())
    approved={row["locus"]:row for row in manifest["primary_evaluation"]}
    ceilings=pd.read_csv("outputs/phase1_split_half_ceiling.csv").set_index("locus")
    panels=pd.read_csv("outputs/t03_discovery_gene_panels.csv")
    rows=[]
    with h5py.File("outputs/phase1_center_trans_profiles.h5","r") as source:
        genes=ad.io.read_elem(source["genes"]).astype(str);loci=ad.io.read_elem(source["loci"]).astype(str)
        targets=np.flatnonzero(loci!="safe_harbour_ntc");ntc=list(loci).index("safe_harbour_ntc")
        all_centers=source["All/centers"][:]
        for pool_id,pool in enumerate(RECEIVER_POOLS):
            full=PoolData(source,pool,loci)
            observed,n,_=full.aggregate(np.flatnonzero(full.group_mouse=="GSM9659883"))
            assert (n>0).all(),"Held-out Systema centroid requires every targeting locus and NTC"
            truth=systema(observed,targets,ntc)
            keep=full.mouse=="GSM9659883"
            controls=full.control[keep].toarray().astype(np.float32);weights=full.weights[keep];labels=full.locus[keep]
            positions=pd.Index(all_centers).get_indexer(full.centers[keep])
            pending={}
            for model in ["cellina_mlp","cellina_gat","spatialprop_raw","spatialprop_tempered"]:
                parent="spatialprop" if model.startswith("spatialprop") else model
                for method in ("hard_zero",*ORACLE_METHODS):
                    cache=Path("outputs/phase3_naive_mouse2_reference.h5")
                    if method=="hard_zero" and cache.exists():
                        with h5py.File(cache,"r") as saved:
                            assert np.array_equal(ad.io.read_elem(saved["genes"]).astype(str),genes)
                            assert np.array_equal(ad.io.read_elem(saved["loci"]).astype(str),loci)
                            raw=saved[f"{pool}/{model}"][:]
                    else:
                        directory="phase2_receiver_deltas" if method=="hard_zero" else "phase3_receiver_deltas"
                        with h5py.File(f"outputs/{directory}/{parent}_GSM9659883.h5","r") as prediction:
                            raw=pooled_log2fc(prediction,model,method,pool_id,positions,controls,weights,labels,len(loci))
                    centered=systema(raw,targets,ntc)
                    for g in targets:
                        locus=str(loci[g]);selected_pool=approved[locus]["receiver_pool"] if locus in approved else "All"
                        if pool!=selected_pool:continue
                        scores=[]
                        for _,panel in panels[(panels.receiver_pool==pool)&(panels.locus==locus)].iterrows():
                            idx=pd.Index(genes).get_indexer(panel.genes.split(";"));assert (idx>=0).all()
                            scores.append(correlation(truth[g,idx],centered[g,idx],np.asarray(json.loads(panel.gene_weights))))
                        assert scores
                        normalizer=approved[locus]["r_ceil_full"] if locus in approved else ceilings.loc[locus,"r_ceil_full"]
                        rho=float(np.mean(scores));eta=rho/normalizer if normalizer>0 else np.nan
                        pending[(model,method,locus)]={"model":model,"intervention":method,"locus":locus,"receiver_pool":pool,
                            "heldout_mouse":"GSM9659883","n_centers":int(n[g]),"spearman_de_weighted":rho,
                            "spearman_raw":correlation(observed[g],raw[g]),"spearman_systema":correlation(truth[g],centered[g]),
                            "r_ceil_full":normalizer,"ceiling_normalized_score":eta,"uses_perturbed_center_rna":method!="hard_zero",
                            "metric_status":"constant_prediction_scored_zero" if np.ptp(centered[g])<1e-12 else "finite"}
            for (model,method,locus),row in pending.items():
                naive=pending[(model,"hard_zero",locus)]["ceiling_normalized_score"];eta=row["ceiling_normalized_score"]
                gain=eta-naive
                row.update({"naive_ceiling_normalized_score":naive,"gain_pct_ceiling":100*gain,
                    "dilution_fraction":1-naive/eta if abs(eta)>1e-12 else np.nan,
                    "gap_recovery_fraction":gain/(1-naive) if 1-naive>1e-12 else np.nan,
                    "diagnostic_only_lrrk2":locus=="Lrrk2","evaluation_scope":"supplementary_all"})
                rows.append(row)
                if locus in approved:rows.append({**row,"evaluation_scope":"primary_high"})
    table=pd.DataFrame(rows);table.to_csv("outputs/phase3_oracle_cis_results.csv",index=False)
    primary=table[table.evaluation_scope=="primary_high"]
    summary=primary.groupby(["model","intervention"]).agg(n_loci=("locus","nunique"),eta=("ceiling_normalized_score","mean"),
        naive_eta=("naive_ceiling_normalized_score","mean"),gain_pct_ceiling=("gain_pct_ceiling","mean")).reset_index()
    tests=[]
    for model,frame in primary[primary.intervention=="oracle_full"].groupby("model"):
        difference=frame.gain_pct_ceiling.to_numpy()
        p=float(wilcoxon(difference,alternative="two-sided").pvalue) if np.any(difference) else 1.
        tests.append({"model":model,"paired_locus_wilcoxon_two_sided_p":p,"oracle_gain_positive":bool(difference.mean()>0)})
    summary.to_csv("outputs/phase3_oracle_summary.csv",index=False)
    Path("outputs/phase3_t07_audit.json").write_text(json.dumps({"task":"T07","status":"completed","heldout_mouse":"GSM9659883",
        "models":["cellina_mlp","cellina_gat","spatialprop_raw"],"n_output_genes":len(genes),"primary_loci":manifest["high_loci"],
        "supplementary_loci":manifest["all_loci"],"centroid_loci":manifest["all_loci"],"Lrrk2_reported":True,
        "normalizer_scope":"approved full-cohort sqrt(rho_full); Mouse 2-only scoring is a mechanistic diagnostic, not the all-animal primary benchmark",
        "score_panels":"unchanged frozen T03 discovery panels and weights","oracle_improvement_tests":tests,
        "hypothesis_policy":"Report signed measured gains, including unsupported hypotheses; never force improvement"},indent=2)+"\n")
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":main()
