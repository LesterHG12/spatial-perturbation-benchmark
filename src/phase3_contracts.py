"""Require measured, fully scoped mechanistic diagnostics rather than expected signs."""
import json
from pathlib import Path
import numpy as np,pandas as pd


def assert_phase3_artifacts(root):
    root=Path(root);manifest=json.loads((root/"primary_evaluation_loci.json").read_text())
    high=set(manifest["high_loci"]);all_loci=set(manifest["all_loci"])
    expected_pool={row["locus"]:row["receiver_pool"] for row in manifest["primary_evaluation"]}
    oracle=pd.read_csv(root/"phase3_oracle_cis_results.csv")
    methods={"hard_zero","oracle_full","oracle_secretome_surfaceome","oracle_intracellular"}
    models={"cellina_mlp","cellina_gat","spatialprop_raw"}
    assert models<=set(oracle.model)
    for model in models:
        for method in methods:
            group=oracle[(oracle.model==model)&(oracle.intervention==method)]
            primary=group[group.evaluation_scope=="primary_high"]
            assert set(primary.locus)==high
            assert set(group[group.evaluation_scope=="supplementary_all"].locus)==all_loci
            assert all(expected_pool[row.locus]==row.receiver_pool for _,row in primary.iterrows())
            assert np.isfinite(primary[["spearman_de_weighted","ceiling_normalized_score","gain_pct_ceiling"]]).all().all()
            assert (group.heldout_mouse=="GSM9659883").all()
            assert (group.uses_perturbed_center_rna==(method!="hard_zero")).all()
    spectral=pd.read_csv(root/"phase3_spectral_collapse.csv")
    observed=spectral[spectral.model=="observed_trans"]
    assert set(observed.locus)==all_loci and set(observed.intervention)=={"observed"},"Missing matched empirical spectral comparison"
    for model in models:
        for method in ["hard_zero","quantile_01","type_swap"]:
            group=spectral[(spectral.model==model)&(spectral.intervention==method)]
            assert set(group.locus)==all_loci and (group.n_output_genes==28990).all()
            assert all(row.receiver_pool==expected_pool[row.locus] for _,row in group[group.locus.isin(high)].iterrows())
            for field in ["macro_energy_fraction","meso_energy_fraction","micro_energy_fraction","residual_energy_fraction","anatomical_region_r2"]:
                assert np.isfinite(group[field]).all() and group[field].between(0,1).all()
            nonzero=group[~group.zero_shift]
            assert np.allclose(nonzero[["macro_energy_fraction","meso_energy_fraction","micro_energy_fraction","residual_energy_fraction"]].sum(axis=1),1,atol=1e-6)
    for model in ["cellina_mlp","cellina_gat","spatialprop"]:
        audit=json.loads((root/f"phase3_jacobian/{model}_audit.json").read_text())
        assert audit["exact_jacobian"] is True and audit["n_edges"]==2000 and audit["n_output_genes"]==28990
        assert audit["heldout_mouse"]=="GSM9659883" and audit["all_edge_nodes_val_ctrl"] is True
        assert audit["guide_positive_edge_nodes"]==0 and audit["min_target_distance_um"]>80
        for name in ["lr_union_mass_fraction","strict_intracellular_mass_fraction","other_or_unknown_mass_fraction"]:
            assert np.isfinite(audit[name]) and -1e-8<=audit[name]<=1+1e-8
        mass_sum=sum(audit[name] for name in ["lr_union_mass_fraction","strict_intracellular_mass_fraction","other_or_unknown_mass_fraction"])
        assert np.isclose(mass_sum,1 if audit["jacobian_mass_defined"] else 0)
        edges=pd.read_csv(root/f"phase3_jacobian/{model}_edges.csv")
        assert len(edges)==2000 and not edges.duplicated(["sender","receiver"]).any()
    smoke=json.loads((root/"phase3_native_api_smoke.json").read_text())
    assert {row["model"] for row in smoke}=={"cellina_mlp","cellina_gat","spatialprop"}
    assert all(row["exact_full_jacobian_parity"] for row in smoke)
