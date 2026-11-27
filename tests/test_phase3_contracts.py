import json,tempfile,unittest
from pathlib import Path
import numpy as np,pandas as pd
from src.phase3_contracts import assert_phase3_artifacts


class DiagnosticContracts(unittest.TestCase):
    def setUp(self):
        Path(".cache/tests").mkdir(parents=True,exist_ok=True)
        self.directory=tempfile.TemporaryDirectory(dir=".cache/tests");self.root=Path(self.directory.name)
        loci=["g1","g2","Lrrk2"];high=loci[:2];models=["cellina_mlp","cellina_gat","spatialprop_raw"]
        (self.root/"primary_evaluation_loci.json").write_text(json.dumps({"high_loci":high,"all_loci":loci,
            "primary_evaluation":[{"locus":g,"receiver_pool":"All"} for g in high]}))
        oracle=[]
        for model in models:
            for method in ["hard_zero","oracle_full","oracle_secretome_surfaceome","oracle_intracellular"]:
                for g in loci:
                    row={"model":model,"intervention":method,"locus":g,"receiver_pool":"All","heldout_mouse":"GSM9659883",
                         "spearman_de_weighted":-0.1,"ceiling_normalized_score":-0.2,"gain_pct_ceiling":-3.,
                         "uses_perturbed_center_rna":method!="hard_zero","evaluation_scope":"supplementary_all"}
                    oracle.append(row)
                    if g in high:oracle.append({**row,"evaluation_scope":"primary_high"})
        pd.DataFrame(oracle).to_csv(self.root/"phase3_oracle_cis_results.csv",index=False)
        spectra=[]
        for model in [*models,"observed_trans"]:
            for method in (["observed"] if model=="observed_trans" else ["hard_zero","quantile_01","type_swap"]):
                for g in loci:spectra.append({"model":model,"intervention":method,"locus":g,"receiver_pool":"All","n_output_genes":28990,
                    "macro_energy_fraction":0.2,"meso_energy_fraction":0.2,"micro_energy_fraction":0.2,"residual_energy_fraction":0.4,
                    "anatomical_region_r2":0.1,"zero_shift":False})
        pd.DataFrame(spectra).to_csv(self.root/"phase3_spectral_collapse.csv",index=False)
        (self.root/"phase3_jacobian").mkdir()
        for model in ["cellina_mlp","cellina_gat","spatialprop"]:
            audit={"exact_jacobian":True,"n_edges":2000,"n_output_genes":28990,"heldout_mouse":"GSM9659883", "all_edge_nodes_val_ctrl":True,
                "guide_positive_edge_nodes":0,"min_target_distance_um":81.,"lr_union_mass_fraction":0.2,
                "strict_intracellular_mass_fraction":0.6,"other_or_unknown_mass_fraction":0.2,"jacobian_mass_defined":True}
            (self.root/f"phase3_jacobian/{model}_audit.json").write_text(json.dumps(audit))
            pd.DataFrame({"sender":np.arange(2000),"receiver":np.arange(2000)+2001}).to_csv(self.root/f"phase3_jacobian/{model}_edges.csv",index=False)
        (self.root/"phase3_native_api_smoke.json").write_text(json.dumps([{"model":m,"exact_full_jacobian_parity":True} for m in ["cellina_mlp","cellina_gat","spatialprop"]]))

    def tearDown(self):self.directory.cleanup()

    def test_negative_mechanistic_results_are_reportable_not_forced_positive(self):assert_phase3_artifacts(self.root)

    def test_missing_empirical_spectral_comparison_fails(self):
        path=self.root/"phase3_spectral_collapse.csv";table=pd.read_csv(path);table[table.model!="observed_trans"].to_csv(path,index=False)
        with self.assertRaisesRegex(AssertionError,"empirical"):assert_phase3_artifacts(self.root)

    def test_approximate_jacobian_cannot_be_labeled_exact(self):
        path=self.root/"phase3_jacobian/cellina_gat_audit.json";audit=json.loads(path.read_text());audit["exact_jacobian"]=False;path.write_text(json.dumps(audit))
        with self.assertRaises(AssertionError):assert_phase3_artifacts(self.root)

    def test_wrong_primary_receiver_pool_fails(self):
        path=self.root/"phase3_oracle_cis_results.csv";table=pd.read_csv(path);table.loc[table.locus=="g1","receiver_pool"]="Glial";table.to_csv(path,index=False)
        with self.assertRaises(AssertionError):assert_phase3_artifacts(self.root)

    def test_final_protocol_gate_retains_oracle_improvement_assertion(self):
        from verify_pipeline_contracts import assert_phase3_diagnostics
        manifest=json.loads((self.root/"primary_evaluation_loci.json").read_text())
        (self.root/"phase3_diagnostics_summary.json").write_text(json.dumps({"primary_evaluation_loci":manifest["high_loci"],
            "supplementary_loci":manifest["all_loci"],"oracle_cis_gain_pct_ceiling":-3.,"macro_rff_energy_fraction":0.2,
            "intracellular_jacobian_mass_fraction":0.6}))
        with self.assertRaisesRegex(AssertionError,"Oracle-Cis"):assert_phase3_diagnostics(str(self.root))
