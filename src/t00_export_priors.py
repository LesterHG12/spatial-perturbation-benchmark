"""Export mouse LIANA/CollecTRI resources with explicit location and orthology provenance."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONHASHSEED"] = "42"
import json
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
import liana as li
import rdata

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.backends.cudnn.deterministic = True


def main():
    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)
    lr = li.rs.select_resource("mouseconsensus").drop_duplicates()
    lr.to_parquet(out / "mouse_lr_consensus_unfiltered.parquet", index=False)
    # CellChat distributes UniProt mouse subcellular-location annotation for all genes,
    # including Sparc even though it is not an interaction ligand in CellChatDB itself.
    info = rdata.read_rda("data/raw/priors/CellChatDB.mouse.rda")["CellChatDB.mouse"]["geneInfo"]
    location = info["Location"].fillna("") + ";" + info["Keywords"].fillna("")
    extracellular = set(info.loc[location.str.contains("Secreted|Extracellular|Cell membrane", case=False), "Symbol"])
    membrane = set(info.loc[location.str.contains("Cell membrane|Cell surface|Plasma membrane", case=False), "Symbol"])
    lr = lr[lr.ligand.map(lambda s: all(g in extracellular for g in s.split("_"))) &
            lr.receptor.map(lambda s: all(g in membrane for g in s.split("_")))].copy()
    lr["location_source"] = "CellChatDB.mouse geneInfo: UniProt subcellular locations/keywords"
    lr.to_parquet(out / "mouse_lr_consensus.parquet", index=False)
    assert "Sparc" in set(lr.ligand) and "Lrp1" in set(lr.receptor)
    assert lr.ligand.str.startswith("Efna").any() and lr.receptor.str.startswith("Epha").any()

    ct = pd.read_csv("data/raw/priors/CollecTRI_regulons.csv")
    hcop = pd.read_csv("data/raw/priors/human_mouse_hcop_fifteen_column.txt.gz", sep="\t", dtype=str)
    hcop["evidence"] = hcop.support.str.count(",") + 1
    mapping = hcop[(hcop.evidence >= 3) & (hcop.human_symbol != "-") & (hcop.mouse_symbol != "-")]
    mapping = mapping[["human_symbol", "mouse_symbol"]].drop_duplicates()
    n_orthologs = mapping.groupby("human_symbol").mouse_symbol.transform("nunique")
    mapping = mapping[n_orthologs <= 5]
    ct = ct[~ct.source.isin(["AP1", "NFKB"])].copy()  # explicit complex removal, as in decoupler
    ct = ct.rename(columns={"source": "human_source", "target": "human_target"})
    ct = ct.merge(mapping.rename(columns={"human_symbol": "human_source", "mouse_symbol": "source"}), on="human_source")
    ct = ct.merge(mapping.rename(columns={"human_symbol": "human_target", "mouse_symbol": "target"}), on="human_target")
    ct = ct.drop_duplicates(["source", "target", "weight"])
    ct["directed"] = True
    ct.to_parquet(out / "mouse_tf_regulons.parquet", index=False)
    assert len(ct) > 0 and ct.directed.all()
    report = {"mouse_lr_pairs_filtered": len(lr), "mouse_regulon_edges": len(ct),
              "lr_source": "LIANA mouseconsensus; CellChat UniProt extracellular/surface location filter",
              "orthology": "HCOP >=3 supporting resources; <=5 orthologs; no symbol-case conversion",
              "collectri_source": "Zenodo 8192729; source->target direction and signed weight preserved",
              "Lrrk2_outgoing_collectri_edges": int((ct.source == "Lrrk2").sum()),
              "note": "A non-TF lacking outgoing CollecTRI edges must not be given fabricated cis edges."}
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/t00_prior_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
