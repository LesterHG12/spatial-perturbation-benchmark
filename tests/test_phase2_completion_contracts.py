"""Reject incomplete benchmark tables without training or provisioning anything."""
import unittest
import pandas as pd
from src.phase2_contracts import REQUIRED_MODELS,INTERVENTIONS,assert_benchmark_table


class BenchmarkCoverage(unittest.TestCase):
    def setUp(self):
        loci=["Lrrk2"]+[f"g{i}" for i in range(16)]
        high=loci[1:4]
        self.manifest={"all_loci":loci,"high_loci":high,
                       "primary_evaluation":[{"locus":locus,"receiver_pool":"All","r_ceil_full":0.5} for locus in high]}
        rows=[]
        for model in REQUIRED_MODELS:
            for method in INTERVENTIONS:
                for locus in loci:
                    row={"model":model,"intervention":method,"locus":locus,"receiver_pool":"All",
                         "evaluation_scope":"supplementary_all","spearman_raw":0.1,"spearman_de_weighted":0.1,
                         "directional_sign_precision_fdr05":0.5,"r_ceil_full":0.5,"ceiling_normalized_score":0.2,
                         "diagnostic_only_lrrk2":locus=="Lrrk2","uses_test_response_labels":model=="systema_pan_centroid"}
                    rows.append(row)
                    if locus in high:rows.append({**row,"evaluation_scope":"primary_high"})
        self.table=pd.DataFrame(rows)

    def test_complete_coverage_passes(self):
        assert_benchmark_table(self.table,self.manifest)

    def test_missing_gat_model_fails(self):
        table=self.table[self.table.model!="vanilla_cellina_gat"]
        with self.assertRaisesRegex(AssertionError,"mandatory"):
            assert_benchmark_table(table,self.manifest)

    def test_missing_intervention_in_one_model_fails(self):
        table=self.table[~((self.table.model=="vanilla_cellina")&(self.table.intervention=="type_swap"))]
        with self.assertRaisesRegex(AssertionError,"Missing intervention"):
            assert_benchmark_table(table,self.manifest)

    def test_missing_lrrk2_sensitivity_fails(self):
        with self.assertRaisesRegex(AssertionError,"supplementary"):
            assert_benchmark_table(self.table[self.table.locus!="Lrrk2"],self.manifest)

    def test_duplicated_rows_fail(self):
        with self.assertRaisesRegex(AssertionError,"Duplicate"):
            assert_benchmark_table(pd.concat([self.table,self.table.iloc[:1]]),self.manifest)

    def test_changed_ceiling_normalizer_fails(self):
        self.table.loc[self.table.evaluation_scope=="primary_high","r_ceil_full"]=0.4
        with self.assertRaisesRegex(AssertionError,"normalizer"):
            assert_benchmark_table(self.table,self.manifest)

    def test_incorrect_normalized_score_fails(self):
        self.table.loc[self.table.evaluation_scope=="primary_high","ceiling_normalized_score"]=0.3
        with self.assertRaisesRegex(AssertionError,"normalized score"):
            assert_benchmark_table(self.table,self.manifest)

    def test_unlabeled_test_derived_centroid_fails(self):
        self.table["uses_test_response_labels"]=False
        with self.assertRaisesRegex(AssertionError,"centroid"):
            assert_benchmark_table(self.table,self.manifest)


if __name__=="__main__":unittest.main()
