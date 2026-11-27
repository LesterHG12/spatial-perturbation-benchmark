"""Verify focused SPAC-seq CPU diagnostics and attach them to the replication audit."""
import json

import numpy as np
import pandas as pd

from src.phase2_runtime import save_json
from src.spac_cis_followup import FOLLOWUP, focus_loci
from src.spac_replication import OUT
from src.t11_models import MODELS, sha256
from src.t13_cpu_summary import T10_LOCK


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def attach_followup(replication, followup):
    replication["cpu_followup"] = {
        "status": followup["status"],
        "audit_path": (FOLLOWUP / "followup_audit.json").as_posix(),
    }
    replication["open_stages"]["T02"] = "Targeted cis QC and matched multi-ring sensitivity complete; full genome-wide cis QC remains open."
    replication["open_stages"]["T08_T09"] = "Pooled blocked spectral and sampled exact Jacobian diagnostics complete for frozen transfer; full within-lung model diagnostics remain open."


def main():
    loci = set(focus_loci())
    for path, digest in T10_LOCK.items():
        assert sha256(path) == digest, f"T10 lock changed: {path}"
    cis = pd.read_csv(FOLLOWUP / "cis_summary.csv")
    assert set(cis.locus) == loci and len(cis) == len(loci)
    cis_report = read_json(FOLLOWUP / "cis_audit.json")
    cis_report["n_tested_target_lfc_negative"] = int((cis.target_tested & cis.target_lfc.lt(0)).sum())
    detected = pd.read_parquet(FOLLOWUP / "cis_gene_tests.parquet")
    assert (detected.detection >= .05 - 1e-12).all() and detected.fdr.between(0, 1).all()
    multiring = pd.read_csv(FOLLOWUP / "multiring_reliability.csv")
    expected = {"knn_15", "juxtacrine_ring_um", "paracrine_ring_um"}
    assert set(multiring.graph) == expected and set(multiring.locus) == loci
    assert multiring.groupby("graph").n_centers.sum().nunique() == 1
    arms = [pd.read_csv(FOLLOWUP / f"spectral_{model}.csv") for model in MODELS]
    spectral = pd.concat(arms, ignore_index=True)
    assert spectral.n_loci.eq(len(loci)).all()
    assert spectral.groupby("model").intervention.nunique().eq(6).all()
    observed = spectral[spectral.intervention == "observed"]
    np.testing.assert_allclose(observed.macro_excess, observed.macro_excess.iloc[0], atol=1e-9)
    jacobian = pd.read_csv(FOLLOWUP / "jacobian_summary.csv")
    edges = pd.read_csv(FOLLOWUP / "jacobian_edges.csv")
    assert set(jacobian.model) == set(MODELS) and jacobian.n_edges.eq(96).all()
    assert (jacobian.lr_mass_fraction + jacobian.strict_intracellular_mass_fraction <= 1 + 1e-10).all()
    for model in MODELS[1:]:
        pair = ["sender_bin", "receiver_bin"]
        np.testing.assert_array_equal(edges.loc[edges.model.eq(MODELS[0]), pair],
                                      edges.loc[edges.model.eq(model), pair])
    spectral.to_csv(FOLLOWUP / "spectral_summary.csv", index=False)
    report = {"status": "focused_frozen_cpu_diagnostics_complete",
              "n_loci": len(loci), "cis": cis_report,
              "multiring": read_json(FOLLOWUP / "multiring_audit.json"),
              "spectral": [read_json(FOLLOWUP / f"spectral_{m}_audit.json") for m in MODELS],
              "jacobian": read_json(FOLLOWUP / "jacobian_audit.json"),
              "T10_lock_verified": True}
    save_json(FOLLOWUP / "followup_audit.json", report)
    path = OUT / "completion_audit.json"
    replication = read_json(path)
    attach_followup(replication, report)
    save_json(path, replication)
    print(spectral[["model", "intervention", "macro_excess", "macro_p_upper"]].to_string(index=False), flush=True)
    print(jacobian[["model", "n_edges", "lr_mass_fraction", "strict_intracellular_mass_fraction"]].to_string(index=False),
          flush=True)
    print("Verified the locked T10 inputs and all targeted SPAC-seq diagnostics.", flush=True)


if __name__ == "__main__":
    main()
