"""Export compact, frozen CPU inputs and exact clean subgraphs before paying for a pod."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["OMP_NUM_THREADS"]="4"
os.environ["OPENBLAS_NUM_THREADS"]="4"
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import hashlib
import json
import time
import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from src.phase2_graphs import make_graph_pack


def main():
    started = time.perf_counter()
    manifest_bytes = Path("outputs/primary_evaluation_loci.json").read_bytes()
    assert json.loads(Path("outputs/phase1_contract_result.json").read_text())["exit_code"]==0
    out = Path("data/processed/phase2_graphs");out.mkdir(exist_ok=True)
    with h5py.File("data/processed/hippo_curated.h5ad","r") as source:
        obs,var = ad.io.read_elem(source["obs"]),ad.io.read_elem(source["var"])
        loci = ad.io.read_elem(source["uns/guide_loci"]).astype(str)
        graph = ad.io.read_elem(source["obsp/knn_15"]).tocsr()
        lr = pd.read_parquet("data/processed/mouse_lr_consensus.parquet")
        lr_genes = {g for value in pd.concat([lr.ligand,lr.receptor]) for g in value.split("_")}
        fold_features = {}
        for mouse in sorted(obs.mouse_id.unique()):
            hvgs = np.load(f"outputs/denoisers/{mouse}.npz")["gene_indices"]
            selected = np.flatnonzero(var.index.isin(lr_genes|set(loci)) | np.isin(np.arange(len(var)),hvgs))
            fold_features[str(mouse)] = selected
        union = np.unique(np.concatenate(list(fold_features.values())))
        counts_all = ad.io.read_elem(source["layers/counts"]).tocsr()
        library = np.asarray(counts_all.sum(axis=1)).ravel().astype(np.float32)
        counts = counts_all[:,union].tocsr().astype(np.float32)
        expression = ad.io.read_elem(source["X"])[:,union].tocsr().astype(np.float32)
        obs["phase2_full_library"] = library
    packed_path = Path("data/processed/phase2_input.h5")
    with h5py.File(packed_path,"w") as output:
        for name,value in {"obs":obs,"var":var.iloc[union],"genes_all":var.index.to_numpy().astype(str),
                "full_gene_indices":union,"loci":loci,"counts":counts,"counts_all":counts_all,"lognorm":expression,"graph":graph}.items():
            ad.io.write_elem(output,name,value,dataset_kwargs={"compression":"lzf"} if sparse.issparse(value) else {})
        folds = output.create_group("fold_features")
        for mouse,indices in fold_features.items():
            folds.create_dataset(mouse,data=np.searchsorted(union,indices))
    all_mice = obs.mouse_id.astype(str).to_numpy()
    clean = obs.is_clean_control.to_numpy() & obs.analysis_eligible.to_numpy()
    targeting = obs.is_targeting_guide.to_numpy()
    distance = obs.min_dist_to_targeting_cell_um.to_numpy()
    audits = []
    for mouse in sorted(fold_features):
        audit = {"heldout_mouse":mouse,"n_features":len(fold_features[mouse])}
        for role,mask in [("train",clean&(all_mice!=mouse)),("val",clean&(all_mice==mouse))]:
            roots = np.flatnonzero(mask)
            assert not targeting[roots].any() and (distance[roots]>80).all()
            path = out/f"{mouse}_{role}.npz"
            if not path.exists():
                pack = make_graph_pack(graph,roots,mask)
                np.savez_compressed(path,**pack)
                print(f"Prepared {mouse} {role}: {len(roots)} clean nodes, {len(pack['nodes'])} packed context nodes",flush=True)
            else:
                saved = np.load(path)
                assert np.array_equal(saved["roots"],roots) and mask[saved["nodes"]].all()
            subgraph = graph[roots][:,roots]
            audit[role+"_nodes"],audit[role+"_edges"] = len(roots),subgraph.nnz
            audit[role+"_min_target_distance_um"] = float(distance[roots].min())
        audits.append(audit)
    with h5py.File("outputs/phase1_center_trans_profiles.h5","r") as profiles:
        centers = profiles["All/centers"][:]
        controls = profiles["All/controls"][:]
        center_labels = ad.io.read_elem(profiles["All/center_locus"]).astype(str)
    infected = (obs.guide_umi_count.to_numpy()>0)|obs.is_perturbed.to_numpy()
    allowed = ~infected & obs.analysis_eligible.to_numpy()
    case_offsets,receivers = [],[]
    for j,center in enumerate(centers):
        local = graph.indices[graph.indptr[center]:graph.indptr[center+1]]
        local = local[allowed[local]]
        case_offsets.extend([j]*len(local));receivers.extend(local.tolist())
    cases = np.asarray(case_offsets,np.int32)
    receivers = np.asarray(receivers,np.int32)
    eval_path = out/"evaluation.npz"
    if not eval_path.exists():
        pack = make_graph_pack(graph,receivers,allowed,center_exception=centers[cases])
        np.savez_compressed(eval_path,**pack,case_index=cases,centers=centers,controls=controls,center_labels=center_labels)
    elif "center_labels" not in np.load(eval_path).files:
        old=np.load(eval_path);cached={key:old[key] for key in old.files};old.close()
        np.savez_compressed(eval_path,**cached,center_labels=center_labels)
    panels = pd.read_csv("outputs/t03_discovery_gene_panels.csv")
    selected_manifest = json.loads(manifest_bytes)
    coverage = []
    for mouse,indices in fold_features.items():
        names = set(var.index[indices])
        for row in selected_manifest["primary_evaluation"]:
            local = panels[(panels.locus==row["locus"])&(panels.receiver_pool==row["receiver_pool"])]
            for _,panel in local.iterrows():
                gene_list = panel.genes.split(";")
                coverage.append({"heldout_mouse":mouse,"locus":row["locus"],"partition_id":int(panel.partition_id),
                    "n_panel_genes":len(gene_list),"n_model_genes":sum(g in names for g in gene_list),"n_output_genes":len(gene_list)})
    pd.DataFrame(coverage).to_csv("outputs/phase2_gene_panel_coverage.csv",index=False)
    report = {"feature_selection":"fold-specific train-only HVG2000 from sealed T01 denoisers, plus all targeting genes and LIANA ligand/receptor subunits",
        "n_union_features":len(union),"n_all_genes":len(var),"folds":audits,"n_matched_centers":len(centers),
        "n_evaluation_receiver_instances":len(receivers),"phase3_prediction_locus":"Lrrk2",
        "output_gene_policy":"native full-gene decoder/readout trained on control counts only; encoder inputs restricted to fold-specific HVG2000 + targets + LR genes; no test-DE gene feature selection",
        "max_gene_count":int(counts_all.data.max()),
        "sender_baseline":"mean expression of the same ten matched uninfected control centers; observed edited-cell profiles are not used as naive sender inputs",
        "evaluation_context":"all guide-positive context nodes removed except the focal sender, whose expression is replaced with its control baseline",
        "primary_evaluation_manifest_sha256":hashlib.sha256(manifest_bytes).hexdigest(),"elapsed_seconds":time.perf_counter()-started}
    assert Path("outputs/primary_evaluation_loci.json").read_bytes()==manifest_bytes
    Path("outputs/phase2_input_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
