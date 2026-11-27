import itertools
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy import sparse, stats
from src.cis_qc import stratum_rank_moments, van_elteren, bh_adjust, cis_gate, evaluate_locus
from verify_pipeline_contracts import assert_t02_cis_qc


class CisQC(unittest.TestCase):
    def test_single_stratum_matches_scipy_tie_corrected_mannwhitney(self):
        a = np.array([[0, 2], [0, 1], [3, 0], [1, 0]], dtype=float)
        b = np.array([[0, 1], [1, 1], [0, 0], [2, 0], [0, 3]], dtype=float)
        z, p = van_elteren([(sparse.csr_matrix(a), sparse.csr_matrix(b))])
        expected = [stats.mannwhitneyu(a[:, j], b[:, j], method="asymptotic", use_continuity=False).pvalue for j in range(2)]
        np.testing.assert_allclose(p, expected)

    def test_moments_match_exact_label_permutation_with_zero_ties(self):
        data = np.array([0, 0, 1, 2, 2, 4], dtype=float)
        ranks = stats.rankdata(data)
        sums = [ranks[list(indices)].sum() for indices in itertools.combinations(range(6), 2)]
        u, v = stratum_rank_moments(sparse.csr_matrix(data[:2, None]), sparse.csr_matrix(data[2:, None]))
        self.assertAlmostEqual(v[0], np.var(sums))
        self.assertAlmostEqual(u[0], ranks[:2].sum() - np.mean(sums))

    def test_constant_genes_and_sign_symmetry(self):
        a, b = sparse.csr_matrix([[0, 3], [0, 4]]), sparse.csr_matrix([[0, 1], [0, 1], [0, 0]])
        z1, p1 = van_elteren([(a, b)])
        z2, p2 = van_elteren([(b, a)])
        self.assertEqual(p1[0], 1)
        np.testing.assert_allclose(p1, p2)
        np.testing.assert_allclose(z1, -z2)

    def test_bh_tested_family(self):
        from statsmodels.stats.multitest import multipletests
        p = np.array([0.01, 0.4, 0.03, 0.001])
        np.testing.assert_allclose(bh_adjust(p), multipletests(p, method="fdr_bh")[1])

    def test_calibrated_gate_requires_benchmark_rank_and_both_counts(self):
        table = pd.DataFrame({"locus": ["Lrrk2"] + [f"g{i}" for i in range(16)],
                              "n_degs_fdr10": [25] + [200]*16, "n_degs_benchmark": [100]+[90]*16,
                              "cohort": "single_targeting_guide_primary"})
        self.assertTrue(cis_gate(table)["passed"])
        table.loc[0, "n_degs_fdr10"] = 24
        self.assertFalse(cis_gate(table)["passed"])
        table.loc[0, "n_degs_fdr10"] = 25
        table.loc[0, "n_degs_benchmark"] = 99
        self.assertFalse(cis_gate(table)["passed"])
        table.loc[0, "n_degs_benchmark"] = 100
        table.loc[1:4, "n_degs_benchmark"] = 110
        self.assertFalse(cis_gate(table)["passed"])
        table.loc[4, "n_degs_benchmark"] = 90
        self.assertTrue(cis_gate(table)["passed"])
        extra = pd.DataFrame({"locus":["Lrrk2_neuronal"],"n_degs_fdr10":[10000],"n_degs_benchmark":[10000],"cohort":["non_gating_sensitivity"]})
        self.assertTrue(cis_gate(pd.concat([table,extra]))["passed"])

    def test_safe_threshold_and_matched_fallback_keep_all_cases(self):
        mouse = ["m1"]*13 + ["m2"]*13
        obs = pd.DataFrame({"mouse_id": mouse, "cell_type": "type", "analysis_eligible": True,
                            "is_clean_control": True, "is_targeting_guide": False, "guide_multiplicity": 0})
        case = np.zeros(26, bool)
        case[[0, 13]] = True
        obs.loc[case, "is_clean_control"] = False
        obs.loc[case, "is_targeting_guide"] = True
        obs.loc[case, "guide_multiplicity"] = 1
        safe = np.zeros(26, bool)
        safe[1:11], safe[14:23] = True, True
        x = sparse.csr_matrix(np.tile([0, 1, 3], (26, 1)), dtype=float)
        summary, values, audit = evaluate_locus(x, obs, case, safe, "Lrrk2")
        self.assertEqual(summary["n_centers_all"], 2)
        self.assertEqual([s["control_source"] for s in audit], ["safe_harbour", "clean_control_fallback"])
        self.assertEqual([s["n_controls"] for s in audit], [10, 12])
        self.assertEqual(summary["n_genes_tested"], 2)
        self.assertTrue(np.isnan(values["fdr_bh"][0]))

    def test_contract_rejects_all_guide_sensitivity_as_primary(self):
        table = pd.DataFrame({"locus": ["Lrrk2"] + [f"g{i}" for i in range(16)],
                              "n_centers_all": 50, "n_genes_tested": 1000,
                              "n_degs_fdr05": 100, "n_degs_fdr10": 200, "n_degs_benchmark": 200,
                              "cohort": "all_guides_secondary", "n_multitarget_centers": 0})
        with patch("verify_pipeline_contracts.pd.read_csv", return_value=table):
            with self.assertRaisesRegex(AssertionError, "single-targeting-guide"):
                assert_t02_cis_qc("unused")
        table["cohort"] = "single_targeting_guide_primary"
        table.loc[0, "n_multitarget_centers"] = 1
        with patch("verify_pipeline_contracts.pd.read_csv", return_value=table):
            with self.assertRaisesRegex(AssertionError, "Multi-target"):
                assert_t02_cis_qc("unused")


if __name__ == "__main__":
    unittest.main()
